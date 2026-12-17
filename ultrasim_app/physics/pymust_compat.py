from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pymust


MM_TO_M = 1e-3
MHZ_TO_HZ = 1e6
US_TO_S = 1e-6


def clone_options(options: pymust.utils.Options | None = None) -> pymust.utils.Options:
    """Return a fresh Options instance so PyMUST's in-place mutations never leak."""
    out = pymust.utils.Options()
    if options is not None:
        for k, v in options.items():
            out[k] = copy.deepcopy(v)
    if "WaitBar" not in out:
        out.WaitBar = False
    return out


def enforce_pitch_width_kerf(
    pitch_m: float,
    width_m: float | None = None,
    kerf_m: float | None = None,
) -> tuple[float, float, float]:
    """Ensure PyMUST's strict invariant `pitch == width + kerf` within float32 eps."""
    pitch = max(float(pitch_m), 1e-6)
    if width_m is not None and width_m > 0:
        width = min(float(width_m), pitch)
        kerf = max(pitch - width, 0.0)
    elif kerf_m is not None and kerf_m >= 0:
        kerf = min(float(kerf_m), pitch * 0.99)
        width = max(pitch - kerf, 1e-6)
    else:
        kerf = 0.1 * pitch
        width = pitch - kerf
    # Ensure exact consistency to avoid PyMUST single-precision assertion failures
    kerf = max(pitch - width, 0.0)
    width = pitch - kerf
    return pitch, width, kerf


def build_linear_or_convex_param(
    *,
    fc_mhz: float = 3.5,
    nelements: int = 64,
    pitch_mm: float = 0.30,
    width_mm: float | None = None,
    kerf_mm: float | None = None,
    bandwidth_pct: float = 75.0,
    height_mm: float = 12.0,
    focus_mm: float = 60.0,
    radius_mm: float = 0.0,
    sound_speed_m_s: float = 1540.0,
    attenuation_db_cm_mhz: float = 0.5,
    fs_multiplier: float = 4.0,
    tx_cycles: float = 1.5,
    tx_freq_sweep_mhz: float = 0.0,
    baffle: str | float = "soft",
    builtin_probe: str | None = None,
) -> pymust.utils.Param:
    """Create a physically consistent PyMUST Param for 1D linear/phased/convex arrays."""
    if builtin_probe:
        param = pymust.getparam(builtin_probe)
    else:
        param = pymust.utils.Param()

    pitch_m, width_m, kerf_m = enforce_pitch_width_kerf(
        pitch_mm * MM_TO_M,
        None if width_mm is None else width_mm * MM_TO_M,
        None if kerf_mm is None else kerf_mm * MM_TO_M,
    )
    param.Nelements = int(nelements)
    param.fc = float(fc_mhz) * MHZ_TO_HZ
    param.pitch = pitch_m
    param.width = width_m
    param.kerf = kerf_m
    param.bandwidth = float(bandwidth_pct)
    param.height = max(float(height_mm) * MM_TO_M, 1e-5)
    param.focus = max(float(focus_mm) * MM_TO_M, 1e-4)
    param.radius = np.inf if radius_mm <= 0 else float(radius_mm) * MM_TO_M
    param.c = float(sound_speed_m_s)
    param.attenuation = max(float(attenuation_db_cm_mhz), 0.0)
    param.fs = max(float(fs_multiplier), 4.0) * param.fc
    param.TXnow = max(float(tx_cycles), 1.0)
    param.TXfreqsweep = (
        None if tx_freq_sweep_mhz <= 0 else float(tx_freq_sweep_mhz) * MHZ_TO_HZ
    )
    param.baffle = baffle
    param.t0 = np.array([0.0], dtype=float)
    return param


def build_matrix3d_param(
    *,
    elements_xy_m: np.ndarray,
    fc_mhz: float = 3.0,
    width_mm: float = 0.25,
    height_mm: float = 0.25,
    bandwidth_pct: float = 75.0,
    sound_speed_m_s: float = 1540.0,
    attenuation_db_cm_mhz: float = 0.5,
    fs_multiplier: float = 4.0,
    tx_cycles: float = 1.5,
    baffle: str | float = "soft",
) -> pymust.utils.Param:
    """Create a PyMUST Param safe for txdelay3, pfield3, simus3, and dasmtx3."""
    elements = np.asarray(elements_xy_m, dtype=float)
    if elements.ndim != 2 or elements.shape[0] != 2:
        raise ValueError("elements_xy_m must have shape (2, N_elements).")
    n_el = elements.shape[1]

    param = pymust.utils.Param()
    param.fc = float(fc_mhz) * MHZ_TO_HZ
    param.elements = elements
    param.Nelements = int(n_el)
    param.width = max(float(width_mm) * MM_TO_M, 1e-6)
    param.height = max(float(height_mm) * MM_TO_M, 1e-6)
    # Workaround for PyMUST 0.1.9 txdelay3.py:190 calling param.getElementPositions()
    param.radius = np.inf
    param.pitch = max(param.width * 1.1, 1e-6)
    param.bandwidth = float(bandwidth_pct)
    param.c = float(sound_speed_m_s)
    param.attenuation = max(float(attenuation_db_cm_mhz), 0.0)
    param.fs = max(float(fs_multiplier), 4.0) * param.fc
    param.TXnow = max(float(tx_cycles), 1.0)
    param.baffle = baffle
    param.t0 = np.array([0.0], dtype=float)
    return param


def safe_txdelay3(
    param: pymust.utils.Param,
    mode: str,
    *,
    focus_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.035),
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    omega_sr: float = 0.5,
) -> np.ndarray:
    """Compute exact 3D transmit delays for arbitrary 2D planar piezo matrices."""
    xe = np.asarray(param.elements[0, :], dtype=float)
    ye = np.asarray(param.elements[1, :], dtype=float)
    c = float(param.c)
    mode = mode.lower().strip()

    if mode == "focused":
        x0, y0, z0 = focus_xyz_m
        d = np.sqrt((xe - x0) ** 2 + (ye - y0) ** 2 + z0**2)
        delays = -np.sign(z0 if z0 != 0 else 1.0) * d / c
    elif mode == "plane":
        tx = math.radians(tilt_x_deg)
        ty = math.radians(tilt_y_deg)
        delays = (xe * math.sin(ty) - ye * math.sin(tx)) / c
    elif mode == "diverging":
        # Virtual source behind the array (z0 < 0) works for BOTH plaid and sparse matrices!
        tx = math.radians(tilt_x_deg)
        ty = math.radians(tilt_y_deg)
        aperture = max(
            float(np.ptp(xe)) + float(param.width),
            float(np.ptp(ye)) + float(param.height),
            1e-3,
        )
        # Half-angle from solid angle omega = 2*pi*(1 - cos(alpha))
        cos_a = max(min(1.0 - omega_sr / (2.0 * math.pi), 0.995), 0.05)
        half_angle = math.acos(cos_a)
        r_vs = max((aperture / 2.0) / max(math.tan(half_angle), 0.05), 2e-3)
        x0 = -r_vs * math.sin(ty) * math.cos(tx)
        y0 = r_vs * math.sin(tx)
        z0 = -r_vs * math.cos(ty) * math.cos(tx)
        d = np.sqrt((xe - x0) ** 2 + (ye - y0) ** 2 + z0**2)
        delays = d / c
    else:
        raise ValueError(f"Unsupported 3D transmit mode: {mode}")

    delays = delays - np.nanmin(delays)
    delays = delays.reshape(1, -1)
    param.TXdelay = delays
    return delays


def safe_pfield3(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    delays_tx: np.ndarray,
    param: pymust.utils.Param,
    *,
    is_quick: bool = False,
    options: pymust.utils.Options | None = None,
) -> np.ndarray:
    """Wrapper around pymust.pfield3 fixing ElementSplitting=[1,1] and 2D slice shape quirks."""
    opt = clone_options(options)
    if is_quick:
        opt.dBThresh = -25
        opt.ElementSplitting = [1, 1]
        opt.FullFrequencyDirectivity = False
        opt.FrequencyStep = 1.5
    elif "ElementSplitting" in opt and isinstance(opt.ElementSplitting, int):
        opt.ElementSplitting = [opt.ElementSplitting, opt.ElementSplitting]

    orig_shape = x.shape
    if x.ndim == 2:
        x3 = x[:, np.newaxis, :]
        y3 = y[:, np.newaxis, :]
        z3 = z[:, np.newaxis, :]
    elif x.ndim == 3:
        x3, y3, z3 = x, y, z
    else:
        raise ValueError("pfield3 coordinates must be 2D or 3D arrays.")

    rp, _, _ = pymust.pfield3(x3, y3, z3, delays_tx, param, isQuick=False, options=opt)
    return np.asarray(rp, dtype=float).reshape(orig_shape)


def safe_bmode(iq: np.ndarray, dynamic_range_db: float = 50.0) -> np.ndarray:
    """Log-compressed B-mode [0..255] matching pymust.bmode without divide-by-zero warnings."""
    env = np.abs(iq)
    vmax = float(np.nanmax(env)) if env.size else 0.0
    if vmax <= 0.0 or not np.isfinite(vmax):
        return np.zeros_like(env, dtype=float)
    eps = vmax * 10.0 ** (-(dynamic_range_db + 20.0) / 20.0)
    db = 20.0 * np.log10(np.maximum(env, eps) / vmax) + float(dynamic_range_db)
    return np.clip(db / float(dynamic_range_db) * 255.0, 0.0, 255.0)
