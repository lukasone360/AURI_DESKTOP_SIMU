from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pymust
from scipy import fft as scipy_fft
from scipy import signal

from ultrasim_app.models import AppScenario


MM_TO_M = 1e-3
MHZ_TO_HZ = 1e6
US_TO_S = 1e-6


class UltrasimError(RuntimeError):
    """Raised when the GUI configuration cannot be executed."""


@dataclass
class SimulationResult:
    scenario: AppScenario
    probe_x_m: np.ndarray
    probe_z_m: np.ndarray
    tx_delays_s: np.ndarray
    x_grid_m: np.ndarray
    z_grid_m: np.ndarray
    rf: np.ndarray
    iq: np.ndarray
    beamformed_iq: np.ndarray
    bmode: np.ndarray
    pressure_field: np.ndarray | None
    rf_stack: np.ndarray | None
    iq_stack: np.ndarray | None
    beamformed_stack: np.ndarray | None
    doppler_velocity: np.ndarray | None
    doppler_variance: np.ndarray | None
    spectral_velocity_axis: np.ndarray | None
    spectral_power: np.ndarray | None
    spectrogram_velocity_axis: np.ndarray | None
    spectrogram_time_axis: np.ndarray | None
    spectrogram_power: np.ndarray | None
    gate_signal: np.ndarray | None
    pulse_time_s: np.ndarray | None
    pulse_waveform: np.ndarray | None


class ManualProbeParam(pymust.utils.Param):
    """Param subclass that lets the app define explicit element positions."""

    def __init__(
        self,
        x_positions_m: np.ndarray,
        z_positions_m: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if z_positions_m is None:
            z_positions_m = np.zeros_like(x_positions_m)
        if len(x_positions_m) != len(z_positions_m):
            raise UltrasimError("Custom x/z element lists must have the same length.")
        self._x_positions = np.asarray(x_positions_m, dtype=float)
        self._z_positions = np.asarray(z_positions_m, dtype=float)

    def getElementPositions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xe = self._x_positions.reshape(1, -1)
        ze = self._z_positions.reshape(1, -1)
        if len(self._x_positions) == 1:
            the = np.zeros_like(self._x_positions)
        else:
            dx = np.gradient(self._x_positions)
            dz = np.gradient(self._z_positions)
            the = -np.arctan2(dz, dx)
        h = np.zeros_like(self._x_positions)
        return xe, ze, the.reshape(1, -1), h.reshape(1, -1)


def _to_m(values_mm: list[float]) -> np.ndarray:
    if not values_mm:
        return np.array([], dtype=float)
    return np.asarray(values_mm, dtype=float) * MM_TO_M


def _comma_list_to_float(values: str) -> list[float]:
    if not values.strip():
        return []
    return [float(item.strip()) for item in values.split(",") if item.strip()]


def _ensure_1d(values: np.ndarray, fallback_length: int, fill_value: float = 0.0) -> np.ndarray:
    if values.size == 0:
        return np.full(fallback_length, fill_value, dtype=float)
    return values.astype(float)


def _centered_positions(nelements: int, pitch_m: float) -> np.ndarray:
    return (np.arange(nelements, dtype=float) - (nelements - 1) / 2.0) * pitch_m


def _safe_normalize(values: np.ndarray) -> np.ndarray:
    vmax = np.max(np.abs(values))
    if vmax <= 0:
        return values
    return values / vmax


def _build_apodization(apodization_name: str, n: int, custom: list[float]) -> np.ndarray:
    name = apodization_name.lower()
    if name == "uniform":
        values = np.ones(n, dtype=float)
    elif name == "hann":
        values = np.hanning(n)
    elif name == "hamming":
        values = np.hamming(n)
    elif name == "blackman":
        values = np.blackman(n)
    elif name == "custom":
        values = np.asarray(custom, dtype=float)
        if values.size != n:
            raise UltrasimError(
                f"Custom apodization length must match the number of elements ({n})."
            )
    else:
        raise UltrasimError(f"Unsupported apodization preset: {apodization_name}")
    return values.reshape(1, -1)


def _estimate_effective_pitch(x_positions_m: np.ndarray, fallback_pitch_m: float) -> float:
    if len(x_positions_m) < 2:
        return fallback_pitch_m
    gaps = np.diff(np.sort(x_positions_m))
    if not np.all(np.isfinite(gaps)) or np.allclose(gaps, 0.0):
        return fallback_pitch_m
    return float(np.median(np.abs(gaps)))


def _angles_to_origo(aperture_length_m: float, tilt_rad: float, width_rad: float) -> tuple[float, float]:
    tilt = np.mod(-tilt_rad + np.pi / 2.0, 2.0 * np.pi) - np.pi / 2.0
    sign_correction = 1.0
    if abs(tilt) > np.pi / 2.0:
        tilt = np.pi - tilt
        sign_correction = -1.0
    z0 = sign_correction * aperture_length_m / (
        np.tan(tilt - width_rad / 2.0) - np.tan(tilt + width_rad / 2.0)
    )
    x0 = sign_correction * z0 * np.tan(width_rad / 2.0 - tilt) + aperture_length_m / 2.0
    return x0 - aperture_length_m / 2.0, z0


def _compute_custom_tx_delays(
    xe: np.ndarray,
    ze: np.ndarray,
    sound_speed_m_s: float,
    mode: str,
    scenario: AppScenario,
) -> np.ndarray:
    tx = scenario.transmit
    if mode == "focused":
        focus_x = tx.focus_x_mm * MM_TO_M
        focus_z = tx.focus_z_mm * MM_TO_M
        distances = np.hypot(xe - focus_x, ze - focus_z)
        sign = 1.0 if focus_z >= 0 else -1.0
        delays = -sign * distances / sound_speed_m_s
    elif mode == "plane":
        tilt = math.radians(tx.plane_tilt_deg)
        delays = (xe * math.sin(tilt) + ze * math.cos(tilt)) / sound_speed_m_s
    elif mode == "circular":
        width = math.radians(tx.circular_width_deg)
        if not (0.0 < width < math.pi):
            raise UltrasimError("Circular wave width must be between 0 and 180 degrees.")
        tilt = math.radians(tx.circular_tilt_deg)
        aperture = max(float(np.max(xe) - np.min(xe)), scenario.probe.pitch_mm * MM_TO_M)
        x0, z0 = _angles_to_origo(aperture, tilt, width)
        delays = -np.sign(z0) * np.hypot(xe - x0, ze - z0) / sound_speed_m_s
    else:
        raise UltrasimError(f"Unsupported transmit mode: {mode}")

    delays = delays - np.nanmin(delays)
    return delays.reshape(1, -1)


def _parse_baffle_value(mode: str, alpha: float) -> str | float:
    mode = mode.lower().strip()
    if mode in {"soft", "rigid"}:
        return mode
    if mode == "alpha":
        return float(alpha)
    return "soft"


def build_param(scenario: AppScenario) -> tuple[pymust.utils.Param, np.ndarray, np.ndarray]:
    probe = scenario.probe
    if probe.mode == "builtin":
        param = pymust.getparam(probe.builtin_name)
        xe, ze, _, _ = param.getElementPositions()
        default_pitch = float(param.pitch)
    else:
        x_positions = _to_m(probe.custom_x_positions_mm)
        z_positions = _to_m(probe.custom_z_positions_mm)
        if x_positions.size == 0:
            x_positions = _centered_positions(
                probe.nelements, probe.pitch_mm * MM_TO_M
            )
        z_positions = _ensure_1d(z_positions, len(x_positions), 0.0)
        param = ManualProbeParam(x_positions, z_positions)
        xe, ze, _, _ = param.getElementPositions()
        default_pitch = _estimate_effective_pitch(x_positions, probe.pitch_mm * MM_TO_M)

    pitch_m = float(default_pitch)
    width_m = min(max(float(probe.width_mm) * MM_TO_M, 1e-6), pitch_m)
    kerf_m = max(pitch_m - width_m, 0.0)
    width_m = pitch_m - kerf_m

    param.Nelements = int(probe.nelements)
    param.fc = float(probe.fc_mhz) * MHZ_TO_HZ
    param.pitch = pitch_m
    param.width = width_m
    param.kerf = kerf_m
    param.bandwidth = float(probe.bandwidth_pct)
    param.height = max(float(probe.height_mm) * MM_TO_M, 1e-6)
    param.focus = max(float(probe.focus_mm) * MM_TO_M, 1e-6)
    param.radius = np.inf if probe.radius_mm <= 0 else float(probe.radius_mm) * MM_TO_M
    param.c = float(probe.sound_speed_m_s)
    param.attenuation = float(probe.attenuation_db_cm_mhz)
    param.fs = max(float(probe.fs_multiplier), 4.0) * param.fc
    param.TXnow = max(float(probe.tx_cycles), 1.0)
    param.TXfreqsweep = (
        None if probe.tx_freq_sweep_mhz <= 0 else float(probe.tx_freq_sweep_mhz) * MHZ_TO_HZ
    )
    param.baffle = _parse_baffle_value(probe.baffle_mode, probe.baffle_alpha)
    param.PRF = float(scenario.transmit.prf_hz)
    param.t0 = np.array([float(scenario.transmit.t0_us) * US_TO_S], dtype=float)
    rx_delay = np.asarray(probe.custom_rx_delay_us, dtype=float) * US_TO_S
    if rx_delay.size:
        if rx_delay.size != param.Nelements:
            raise UltrasimError(
                f"RX delay list must have {param.Nelements} entries."
            )
        param.RXdelay = rx_delay.reshape(1, -1)
    xe, ze, _, _ = param.getElementPositions()
    return param, xe.flatten(), ze.flatten()


def compute_tx_delays(
    param: pymust.utils.Param,
    probe_x_m: np.ndarray,
    probe_z_m: np.ndarray,
    scenario: AppScenario,
    apodization: np.ndarray,
) -> np.ndarray:
    if isinstance(param, ManualProbeParam):
        delays = _compute_custom_tx_delays(
            probe_x_m,
            probe_z_m,
            float(param.c),
            scenario.transmit.mode,
            scenario,
        )
    else:
        tx = scenario.transmit
        if tx.mode == "focused":
            delays = pymust.txdelay(tx.focus_x_mm * MM_TO_M, tx.focus_z_mm * MM_TO_M, param)
        elif tx.mode == "plane":
            delays = pymust.txdelay(param, math.radians(tx.plane_tilt_deg))
        elif tx.mode == "circular":
            delays = pymust.txdelay(
                param,
                math.radians(tx.circular_tilt_deg),
                math.radians(tx.circular_width_deg),
            )
        else:
            raise UltrasimError(f"Unsupported transmit mode: {tx.mode}")

    delays = np.asarray(delays, dtype=float)
    disabled = np.isclose(apodization.flatten(), 0.0)
    if disabled.any():
        delays = delays.copy()
        delays[:, disabled] = np.nan
    param.TXdelay = delays
    return delays


def _build_options(scenario: AppScenario) -> pymust.utils.Options:
    options = pymust.utils.Options()
    options.dBThresh = float(scenario.advanced.dB_threshold_db)
    options.FrequencyStep = float(scenario.advanced.frequency_step_scale)
    options.FullFrequencyDirectivity = bool(
        scenario.advanced.full_frequency_directivity
    )
    if scenario.advanced.element_splitting > 0:
        options.ElementSplitting = int(scenario.advanced.element_splitting)
    options.WaitBar = False
    return options


def _build_image_grid(
    scenario: AppScenario,
    param: pymust.utils.Param,
) -> tuple[np.ndarray, np.ndarray]:
    grid = scenario.grid
    if grid.mode == "polar":
        size = np.array([grid.nz, grid.nx], dtype=int)
        zmax = grid.z_max_mm * MM_TO_M
        if np.isfinite(param.radius):
            x_grid, z_grid = pymust.impolgrid(size, zmax, param)
        else:
            x_grid, z_grid = pymust.impolgrid(
                size,
                zmax,
                math.radians(grid.polar_width_deg),
                param,
            )
    else:
        x = np.linspace(grid.x_min_mm * MM_TO_M, grid.x_max_mm * MM_TO_M, grid.nx)
        z = np.linspace(grid.z_min_mm * MM_TO_M, grid.z_max_mm * MM_TO_M, grid.nz)
        x_grid, z_grid = np.meshgrid(x, z)
    return x_grid, z_grid


def _extract_scatterers(scenario: AppScenario) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scatterers = scenario.scatterers
    xs = _to_m(scatterers.xs_mm)
    ys = _ensure_1d(_to_m(scatterers.ys_mm), len(xs), 0.0)
    zs = _to_m(scatterers.zs_mm)
    rc = np.asarray(scatterers.rc, dtype=float)
    vx = _ensure_1d(_to_m(scatterers.vx_mm_s), len(xs), 0.0)
    vz = _ensure_1d(_to_m(scatterers.vz_mm_s), len(xs), 0.0)
    if xs.size == 0 or zs.size == 0 or rc.size == 0:
        raise UltrasimError("No scatterers are defined. Generate or import a map first.")
    if not (len(xs) == len(zs) == len(rc)):
        raise UltrasimError("Scatterer x/z/rc arrays must have the same length.")
    return xs, ys, zs, rc, vx, vz


def _configure_beamforming_param(
    param: pymust.utils.Param,
    scenario: AppScenario,
) -> pymust.utils.Param:
    beam_param = param.copy()
    recon = scenario.reconstruction
    if recon.fnumber_mode == "auto":
        beam_param.fnumber = None
    elif recon.fnumber_mode == "full":
        beam_param.fnumber = 0.0
    else:
        beam_param.fnumber = float(recon.fnumber_value)
    beam_param.RXangle = math.radians(recon.rx_angle_deg)
    beam_param.useVirtualSource = bool(recon.use_virtual_source)
    return beam_param


def _beamform_iq_stack(
    iq_stack: np.ndarray,
    x_grid_m: np.ndarray,
    z_grid_m: np.ndarray,
    tx_delays_s: np.ndarray,
    param: pymust.utils.Param,
    interpolation: str,
) -> np.ndarray:
    shape_hint = 1j * np.asarray(iq_stack.shape[:2])
    param.TXdelay = tx_delays_s
    das_matrix = pymust.dasmtx(shape_hint, x_grid_m, z_grid_m, param, interpolation)
    if iq_stack.ndim == 2:
        return pymust.utils.applyDasMTX(das_matrix, iq_stack, x_grid_m.shape)
    frames = iq_stack.shape[2]
    flat_stack = np.reshape(
        iq_stack, (iq_stack.shape[0] * iq_stack.shape[1], frames), order="F"
    )
    beamformed = das_matrix @ flat_stack
    return np.reshape(
        beamformed, (x_grid_m.shape[0], x_grid_m.shape[1], frames), order="F"
    )


def _apply_tgc_framewise(signals: np.ndarray) -> np.ndarray:
    if signals.ndim == 2:
        corrected, _ = pymust.tgc(signals)
        return corrected
    corrected_frames = []
    for index in range(signals.shape[2]):
        corrected, _ = pymust.tgc(signals[:, :, index])
        corrected_frames.append(corrected)
    return np.stack(corrected_frames, axis=2)


def _poly_filter(stack: np.ndarray, order: int) -> np.ndarray:
    if order <= 0:
        return stack - np.mean(stack, axis=2, keepdims=True)
    n_frames = stack.shape[2]
    t = np.linspace(-1.0, 1.0, n_frames)
    vandermonde = np.polynomial.legendre.legvander(t, order)
    projector = np.eye(n_frames) - vandermonde @ np.linalg.pinv(vandermonde)
    flat = stack.reshape(-1, n_frames)
    filtered = flat @ projector.T
    return filtered.reshape(stack.shape)


def _dct_filter(stack: np.ndarray, order: int) -> np.ndarray:
    n_frames = stack.shape[2]
    flat = stack.reshape(-1, n_frames)
    coeff = scipy_fft.dct(flat, type=2, norm="ortho", axis=1)
    coeff[:, : max(order, 1)] = 0.0
    filtered = scipy_fft.idct(coeff, type=2, norm="ortho", axis=1)
    return filtered.reshape(stack.shape)


def _svd_filter(stack: np.ndarray, order: int) -> np.ndarray:
    n_frames = stack.shape[2]
    flat = stack.reshape(-1, n_frames)
    u, singular_values, vh = np.linalg.svd(flat, full_matrices=False)
    if order >= len(singular_values):
        return np.zeros_like(stack)
    filtered = (u[:, order:] * singular_values[order:]) @ vh[order:, :]
    return filtered.reshape(stack.shape)


def apply_wall_filter(stack: np.ndarray, method: str, order: int) -> np.ndarray:
    method = method.lower().strip()
    if method == "none":
        return stack
    if stack.ndim != 3:
        raise UltrasimError("Wall filtering expects a 3-D IQ stack.")
    if stack.shape[2] < 2:
        return stack
    if method == "poly":
        return _poly_filter(stack, order)
    if method == "dct":
        return _dct_filter(stack, max(order, 1))
    if method == "svd":
        return _svd_filter(stack, max(order, 1))
    raise UltrasimError(f"Unsupported wall filter method: {method}")


def _sample_gate_signal(
    stack: np.ndarray,
    x_grid_m: np.ndarray,
    z_grid_m: np.ndarray,
    gate_x_m: float,
    gate_z_m: float,
    gate_radius_m: float,
) -> np.ndarray:
    if stack is None or stack.ndim != 3:
        raise UltrasimError("Spectral Doppler requires a repeated beamformed IQ stack.")
    distances = np.hypot(x_grid_m - gate_x_m, z_grid_m - gate_z_m)
    mask = distances <= gate_radius_m
    if not np.any(mask):
        nearest = np.unravel_index(np.argmin(distances), distances.shape)
        mask = np.zeros_like(distances, dtype=bool)
        mask[nearest] = True
    spatial = stack[mask, :]
    return np.mean(spatial, axis=0)


def _compute_spectral_outputs(
    gate_signal: np.ndarray,
    param: pymust.utils.Param,
    prf_hz: float,
    lag: int,
    window: int,
    overlap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    nyquist_velocity = pymust.getNyquistVelocity(param, lag=lag)
    frequency_axis = np.fft.fftshift(np.fft.fftfreq(len(gate_signal), d=1.0 / prf_hz))
    velocity_axis = frequency_axis / (prf_hz / 2.0) * nyquist_velocity
    spectral_power = np.abs(np.fft.fftshift(np.fft.fft(gate_signal)))

    if len(gate_signal) < max(window, 4):
        return velocity_axis, spectral_power, None, None, None

    nperseg = min(window, len(gate_signal))
    noverlap = min(overlap, max(nperseg - 1, 0))
    frequencies, times, spectrum = signal.spectrogram(
        gate_signal,
        fs=prf_hz,
        nperseg=nperseg,
        noverlap=noverlap,
        mode="magnitude",
        scaling="spectrum",
        return_onesided=False,
    )
    frequencies = np.fft.fftshift(frequencies)
    spectrum = np.fft.fftshift(spectrum, axes=0)
    velocity_spectrogram_axis = frequencies / (prf_hz / 2.0) * nyquist_velocity
    return velocity_axis, spectral_power, velocity_spectrogram_axis, times, spectrum


def create_scatterer_map(scenario: AppScenario) -> None:
    preset = scenario.scatterer_preset
    rng = np.random.default_rng(preset.seed)
    roidim = np.array([preset.width_mm * MM_TO_M, preset.depth_mm * MM_TO_M], dtype=float)
    meandist = preset.meandist_mm * MM_TO_M
    name = preset.preset_name

    if name == "point_targets":
        xs = np.zeros(len(preset.point_target_depths_mm), dtype=float)
        zs = np.asarray(preset.point_target_depths_mm, dtype=float) * MM_TO_M
        rc = np.linspace(1.0, 0.6, len(zs))
        ys = np.zeros_like(xs)
        vx = np.zeros_like(xs)
        vy = np.zeros_like(xs)
        vz = np.zeros_like(xs)
    elif name == "moving_pair":
        xs = np.array([0.0, 0.0, 0.0], dtype=float)
        ys = np.zeros_like(xs)
        zs = np.array([35.0, 35.0, 45.0], dtype=float) * MM_TO_M
        rc = np.array([1.0, 0.8, 0.15], dtype=float)
        vx = np.zeros_like(xs)
        vy = np.zeros_like(xs)
        vz = np.array([80.0, -80.0, 0.0], dtype=float) * MM_TO_M
    else:
        xs, ys, zs, rc = pymust.genscat(roidim, float(meandist))
        rc = rc * preset.background_gain
        vx = np.zeros_like(xs)
        vy = np.zeros_like(xs)
        vz = np.zeros_like(xs)
        if name == "cyst_phantom":
            center_x = preset.cyst_center_x_mm * MM_TO_M
            center_z = preset.cyst_center_z_mm * MM_TO_M
            radius = preset.cyst_radius_mm * MM_TO_M
            inside = np.hypot(xs - center_x, zs - center_z) <= radius
            rc = rc.copy()
            rc[inside] *= 0.04
        elif name == "flow_tube":
            center_x = preset.tube_center_x_mm * MM_TO_M
            center_z = preset.tube_center_z_mm * MM_TO_M
            radius = preset.tube_radius_mm * MM_TO_M
            inside = np.hypot(xs - center_x, zs - center_z) <= radius
            rc = rc.copy()
            rc[inside] *= 1.6
            norm = np.clip(1.0 - ((xs - center_x) / radius) ** 2, 0.0, 1.0)
            vz[inside] = preset.peak_velocity_mm_s * MM_TO_M * norm[inside]
        elif name != "speckle_box":
            raise UltrasimError(f"Unknown scatterer preset: {name}")

    order = rng.permutation(len(xs))
    scenario.scatterers.name = name
    scenario.scatterers.source = "preset"
    scenario.scatterers.xs_mm = (xs[order] / MM_TO_M).tolist()
    scenario.scatterers.ys_mm = (ys[order] / MM_TO_M).tolist()
    scenario.scatterers.zs_mm = (zs[order] / MM_TO_M).tolist()
    scenario.scatterers.rc = rc[order].tolist()
    scenario.scatterers.vx_mm_s = (vx[order] / MM_TO_M).tolist()
    scenario.scatterers.vy_mm_s = (vy[order] / MM_TO_M).tolist()
    scenario.scatterers.vz_mm_s = (vz[order] / MM_TO_M).tolist()


def load_scatterers_from_file(path: str | Path, scenario: AppScenario) -> None:
    file_path = Path(path)
    if not file_path.exists():
        raise UltrasimError(f"Scatterer file not found: {file_path}")
    if file_path.suffix.lower() == ".npz":
        payload = np.load(file_path)
        xs = np.asarray(payload["x"], dtype=float)
        zs = np.asarray(payload["z"], dtype=float)
        rc = np.asarray(payload["rc"], dtype=float)
        ys = np.asarray(payload["y"], dtype=float) if "y" in payload else np.zeros_like(xs)
        vx = np.asarray(payload["vx"], dtype=float) if "vx" in payload else np.zeros_like(xs)
        vy = np.asarray(payload["vy"], dtype=float) if "vy" in payload else np.zeros_like(xs)
        vz = np.asarray(payload["vz"], dtype=float) if "vz" in payload else np.zeros_like(xs)
    else:
        array = np.genfromtxt(file_path, delimiter=",", names=True)
        names = {name.lower(): name for name in array.dtype.names or []}
        if not {"x", "z", "rc"}.issubset(names):
            raise UltrasimError(
                "CSV scatterer imports must expose x,z,rc headers, with optional y,vx,vy,vz."
            )
        xs = np.asarray(array[names["x"]], dtype=float)
        zs = np.asarray(array[names["z"]], dtype=float)
        rc = np.asarray(array[names["rc"]], dtype=float)
        ys = np.asarray(array[names["y"]], dtype=float) if "y" in names else np.zeros_like(xs)
        vx = np.asarray(array[names["vx"]], dtype=float) if "vx" in names else np.zeros_like(xs)
        vy = np.asarray(array[names["vy"]], dtype=float) if "vy" in names else np.zeros_like(xs)
        vz = np.asarray(array[names["vz"]], dtype=float) if "vz" in names else np.zeros_like(xs)

    scenario.scatterers.name = file_path.stem
    scenario.scatterers.source = str(file_path)
    scenario.scatterers.xs_mm = xs.tolist()
    scenario.scatterers.ys_mm = ys.tolist()
    scenario.scatterers.zs_mm = zs.tolist()
    scenario.scatterers.rc = rc.tolist()
    scenario.scatterers.vx_mm_s = vx.tolist()
    scenario.scatterers.vy_mm_s = vy.tolist()
    scenario.scatterers.vz_mm_s = vz.tolist()


def run_simulation(scenario: AppScenario) -> SimulationResult:
    param, probe_x_m, probe_z_m = build_param(scenario)
    options = _build_options(scenario)
    apodization = _build_apodization(
        scenario.transmit.apodization,
        param.Nelements,
        scenario.transmit.custom_apodization,
    )
    param.TXapodization = apodization
    param.passive = bool(scenario.transmit.passive_imaging)
    tx_delays_s = compute_tx_delays(param, probe_x_m, probe_z_m, scenario, apodization)

    xs, ys, zs, rc, vx, vz = _extract_scatterers(scenario)
    x_grid_m, z_grid_m = _build_image_grid(scenario, param)
    beam_param = _configure_beamforming_param(param, scenario)

    repetitions = max(int(scenario.transmit.repetitions), 1)
    use_repetitions = bool(scenario.doppler.enabled and repetitions > 1)

    rf_stack_list: list[np.ndarray] = []
    for rep_index in range(repetitions):
        x_rep = xs + vx * rep_index / scenario.transmit.prf_hz
        z_rep = zs + vz * rep_index / scenario.transmit.prf_hz
        if np.allclose(ys, 0.0):
            rf_frame, _ = pymust.simus(x_rep, z_rep, rc, tx_delays_s, param, options)
        else:
            rf_frame, _ = pymust.simus(x_rep, ys, z_rep, rc, tx_delays_s, param, options)
        rf_stack_list.append(rf_frame)

    rf_stack = (
        np.stack(rf_stack_list, axis=2) if repetitions > 1 else rf_stack_list[0]
    )
    if scenario.reconstruction.apply_tgc:
        rf_stack = _apply_tgc_framewise(rf_stack)

    iq_stack = pymust.rf2iq(rf_stack, param)
    beamformed_stack = _beamform_iq_stack(
        iq_stack if repetitions > 1 else iq_stack,
        x_grid_m,
        z_grid_m,
        tx_delays_s,
        beam_param,
        scenario.reconstruction.interpolation,
    )
    if repetitions == 1:
        beamformed_iq = beamformed_stack
        bmode = pymust.bmode(beamformed_iq, scenario.reconstruction.dynamic_range_db)
    else:
        beamformed_iq = beamformed_stack[:, :, 0]
        bmode = pymust.bmode(beamformed_stack[:, :, 0], scenario.reconstruction.dynamic_range_db)

    pressure_field = None
    if scenario.reconstruction.compute_pressure_field:
        pfield_input = None if np.allclose(ys, 0.0) else np.zeros_like(x_grid_m)
        pfield_options = _build_options(scenario)
        pressure_field, _, _ = pymust.pfield(
            x_grid_m,
            pfield_input,
            z_grid_m,
            tx_delays_s,
            param,
            isQuick=scenario.reconstruction.quick_pressure_field,
            options=pfield_options,
        )

    doppler_velocity = None
    doppler_variance = None
    spectral_velocity_axis = None
    spectral_power = None
    spectrogram_velocity_axis = None
    spectrogram_time_axis = None
    spectrogram_power = None
    gate_signal = None

    if use_repetitions:
        filtered_stack = apply_wall_filter(
            beamformed_stack,
            scenario.doppler.wall_filter_method,
            scenario.doppler.wall_filter_order,
        )
        doppler_velocity, doppler_variance = pymust.iq2doppler(
            filtered_stack,
            beam_param,
            np.array(
                [
                    int(scenario.doppler.spatial_average_z),
                    int(scenario.doppler.spatial_average_x),
                ],
                dtype=int,
            ),
            int(scenario.doppler.lag),
        )
        gate_signal = _sample_gate_signal(
            filtered_stack,
            x_grid_m,
            z_grid_m,
            scenario.doppler.gate_x_mm * MM_TO_M,
            scenario.doppler.gate_z_mm * MM_TO_M,
            scenario.doppler.gate_radius_mm * MM_TO_M,
        )
        (
            spectral_velocity_axis,
            spectral_power,
            spectrogram_velocity_axis,
            spectrogram_time_axis,
            spectrogram_power,
        ) = _compute_spectral_outputs(
            gate_signal,
            beam_param,
            scenario.transmit.prf_hz,
            int(scenario.doppler.lag),
            int(scenario.doppler.spectral_window),
            int(scenario.doppler.spectral_overlap),
        )

    pulse_time_s = None
    pulse_waveform = None
    try:
        pulse_waveform, pulse_time_s = pymust.getpulse(param, 2)
    except Exception:
        pulse_waveform = None
        pulse_time_s = None

    if repetitions == 1:
        rf_single = rf_stack
        iq_single = iq_stack
        rf_stack_out = None
        iq_stack_out = None
        beamformed_stack_out = None
    else:
        rf_single = rf_stack[:, :, 0]
        iq_single = iq_stack[:, :, 0]
        rf_stack_out = rf_stack
        iq_stack_out = iq_stack
        beamformed_stack_out = beamformed_stack

    return SimulationResult(
        scenario=scenario,
        probe_x_m=probe_x_m,
        probe_z_m=probe_z_m,
        tx_delays_s=tx_delays_s,
        x_grid_m=x_grid_m,
        z_grid_m=z_grid_m,
        rf=rf_single,
        iq=iq_single,
        beamformed_iq=beamformed_iq,
        bmode=bmode,
        pressure_field=pressure_field,
        rf_stack=rf_stack_out,
        iq_stack=iq_stack_out,
        beamformed_stack=beamformed_stack_out,
        doppler_velocity=doppler_velocity,
        doppler_variance=doppler_variance,
        spectral_velocity_axis=spectral_velocity_axis,
        spectral_power=spectral_power,
        spectrogram_velocity_axis=spectrogram_velocity_axis,
        spectrogram_time_axis=spectrogram_time_axis,
        spectrogram_power=spectrogram_power,
        gate_signal=gate_signal,
        pulse_time_s=pulse_time_s,
        pulse_waveform=pulse_waveform,
    )
