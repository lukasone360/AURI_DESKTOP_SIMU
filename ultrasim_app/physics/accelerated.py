from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pymust
from pymust import getpulse, utils

from ultrasim_app.physics.pymust_compat import clone_options, safe_bmode


SequenceMode = Literal["cpwc", "diverging", "focused_scan", "sta", "single_focused"]


@dataclass
class MultiAngleResult:
    """Result of a multi-transmit PyMUST 2D acquisition & beamforming sequence."""

    rf_stack: np.ndarray  # (n_samples, n_elements, n_tx)
    iq_stack: np.ndarray  # (n_samples, n_elements, n_tx)
    bf_iq_per_tx: np.ndarray  # (nz, nx, n_tx)
    compounded_iq: np.ndarray  # (nz, nx)
    bmode: np.ndarray  # (nz, nx) in [0..255]
    coherence_map: np.ndarray  # (nz, nx) in [0..1] (spatial/angular coherence)
    tx_delays_list: list[np.ndarray]
    angles_deg: list[float]


def _obliquity_factor(sin_t: np.ndarray, baffle: str | float) -> np.ndarray:
    cos_t = np.sqrt(np.maximum(1.0 - sin_t**2, 0.0))
    if baffle == "rigid":
        return np.ones_like(sin_t, dtype=np.float32)
    if baffle == "soft":
        return cos_t.astype(np.float32)
    alpha = float(baffle)
    return (cos_t / (cos_t + alpha + 1e-12)).astype(np.float32)


def simus_batch_2d(
    x: np.ndarray,
    z: np.ndarray,
    rc: np.ndarray,
    delays_list: list[np.ndarray],
    param: pymust.utils.Param,
    options: pymust.utils.Options | None = None,
    apod_list: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Exact batched 2D PyMUST RF simulation for multiple transmit delay laws.

    Mathematically identical to calling `pymust.simus(x, z, rc, d, param, options)`
    for every delay vector `d` in `delays_list`, while computing the geometry-only
    element-to-scatterer Fraunhofer Green's transfer matrix `RPmono(f_k)` only ONCE
    per frequency sample and multiplying by all transmit laws via BLAS CGEMM.

    Returns RF array of shape `(n_samples, N_elements, n_tx)`.
    """
    if len(delays_list) == 0:
        raise ValueError("delays_list must contain at least one transmit delay vector.")

    opt = clone_options(options)
    p = param.copy()
    p = p.ignoreCaseInFieldNames()
    opt = opt.ignoreCaseInFieldNames()

    x_arr = np.asarray(x, dtype=np.float32).reshape(-1, 1)
    z_arr = np.asarray(z, dtype=np.float32).reshape(-1, 1)
    rc_arr = np.asarray(rc, dtype=np.float32).reshape(-1, 1)
    n_scat = x_arr.shape[0]
    if n_scat == 0:
        raise ValueError("Scatterer arrays cannot be empty.")

    c = float(p.get("c", 1540.0))
    fc = float(p.fc)
    fs = float(p.get("fs", 4.0 * fc))
    alpha_db = float(p.get("attenuation", 0.0))
    n_el = int(p.Nelements)
    element_width = float(p.width)
    baffle = p.get("baffle", "soft")
    now = float(p.get("TXnow", 1.0))
    freq_sweep = p.get("TXfreqsweep", None)
    radius = float(p.get("radius", np.inf))

    rx_delay = p.get("RXdelay", None)
    if rx_delay is None:
        rx_delay_arr = np.zeros((1, n_el), dtype=np.float32)
    else:
        rx_delay_arr = np.asarray(rx_delay, dtype=np.float32).reshape(1, n_el)

    db_thresh = float(opt.get("dBThresh", -100.0))
    freq_step_scale = float(opt.get("FrequencyStep", 1.0))
    is_ffd = bool(opt.get("FullFrequencyDirectivity", False))

    if opt.get("ElementSplitting", None) is not None and int(opt.ElementSplitting) > 0:
        M = int(opt.ElementSplitting)
    else:
        lambda_min = c / (fc * (1.0 + float(p.get("bandwidth", 75.0)) / 200.0))
        M = max(int(math.ceil(element_width / lambda_min)), 1)

    xe, ze, the, h = p.getElementPositions()
    xe = np.asarray(xe, dtype=np.float32)
    ze = np.asarray(ze, dtype=np.float32)
    the = np.asarray(the, dtype=np.float32)
    h = np.asarray(h, dtype=np.float32)

    # Prepare batched delays & apodizations: shape (n_el, n_tx)
    n_tx = len(delays_list)
    delays_mat = np.zeros((n_el, n_tx), dtype=np.float32)
    apod_mat = np.ones((n_el, n_tx), dtype=np.float32)
    default_apod = p.get("TXapodization", None)
    if default_apod is None:
        default_apod_vec = np.ones(n_el, dtype=np.float32)
    else:
        default_apod_vec = np.asarray(default_apod, dtype=np.float32).reshape(n_el)

    max_tx_delay = 0.0
    for b, d_raw in enumerate(delays_list):
        d = np.asarray(d_raw, dtype=np.float32).reshape(n_el)
        a = (
            default_apod_vec.copy()
            if apod_list is None
            else np.asarray(apod_list[b], dtype=np.float32).reshape(n_el)
        )
        nan_mask = np.isnan(d)
        if np.any(nan_mask):
            a[nan_mask] = 0.0
            d = np.where(nan_mask, 0.0, d)
        valid = d[~nan_mask]
        if valid.size:
            max_tx_delay = max(max_tx_delay, float(np.max(valid)))
        delays_mat[:, b] = d
        apod_mat[:, b] = a

    # Maximum propagation distance (matches pymust.simus exactly)
    d2_max = (x_arr - xe) ** 2 + (z_arr - ze) ** 2
    max_d = float(np.sqrt(np.max(d2_max)))
    _, tp = pymust.getpulse(p, 2)
    max_d += float(tp[-1]) * c

    max_delay_all = max(max_tx_delay, float(np.max(rx_delay_arr)))
    df = 1.0 / 2.0 / (2.0 * max_d / c + max_delay_all)
    df *= freq_step_scale
    Nf = int(2 * math.ceil(fc / df) + 1)
    f_full = np.linspace(0.0, 2.0 * fc, Nf)
    df = float(f_full[1])

    pulse_spectrum_fn = p.getPulseSpectrumFunction(freq_sweep)
    probe_spectrum_fn = p.getProbeFunction()
    S = np.abs(pulse_spectrum_fn(2.0 * np.pi * f_full) * probe_spectrum_fn(2.0 * np.pi * f_full))
    g_db = 20.0 * np.log10(1e-200 + S / np.max(S))
    idx_valid = np.where(g_db > db_thresh)[0]
    idx_mask = np.zeros(Nf, dtype=bool)
    idx_mask[idx_valid[0] : idx_valid[-1] + 1] = True

    f = f_full[idx_mask]
    n_sampling = len(f)
    pulse_spect = pulse_spectrum_fn(2.0 * np.pi * f).astype(np.complex64)
    probe_spect = probe_spectrum_fn(2.0 * np.pi * f).astype(np.complex64)

    # Sub-element geometry (exact match to pymust.pfield)
    seg_length = element_width / M
    tmp = (-element_width / 2.0 + seg_length / 2.0 + np.arange(M) * seg_length).astype(np.float32)
    xi = tmp.reshape(1, 1, M) * np.cos(the)[:, :, np.newaxis]
    zi = tmp.reshape(1, 1, M) * np.sin(-the)[:, :, np.newaxis]

    is_out = (z_arr < 0.0).reshape(-1)
    if np.isfinite(radius):
        is_out = np.logical_or(
            is_out, ((x_arr**2 + (z_arr + h[0, 0]) ** 2) <= radius**2).reshape(-1)
        )

    dxi = x_arr[:, :, np.newaxis] - xi - xe.reshape(1, -1, 1)
    dzi = z_arr[:, :, np.newaxis] - zi - ze.reshape(1, -1, 1)
    d2 = dxi**2 + dzi**2
    r = np.sqrt(d2).astype(np.float32)
    small_d = np.float32(c / fc / 2.0)
    r[r < small_d] = small_d

    eps_sp = np.finfo(np.float32).eps
    sin_raw = np.clip((dxi + eps_sp) / (np.sqrt(d2) + eps_sp), -1.0, 1.0)
    th = np.arcsin(sin_raw) - the.reshape(1, -1, 1)
    sin_t = np.sin(th).astype(np.float32)
    obli_fac = _obliquity_factor(sin_t, baffle)

    # Wavenumbers & recursive phase-advance arrays
    kw0 = float(2.0 * np.pi * f[0] / c)
    kwa0 = float(alpha_db / 8.69 * f[0] / 1e6 * 1e2)
    exp_arr = np.exp(-kwa0 * r + 1j * np.mod(kw0 * r, 2.0 * np.pi)).astype(np.complex64)
    dkw = float(2.0 * np.pi * df / c)
    dkwa = float(alpha_db / 8.69 * df / 1e6 * 1e2)
    exp_df = np.exp((-dkwa + 1j * dkw) * r).astype(np.complex64)

    exp_arr = (exp_arr * obli_fac / np.sqrt(r)).astype(np.complex64)
    if not is_ffd:
        kc = float(2.0 * np.pi * fc / c)
        arg = np.abs(kc * seg_length / 2.0 * sin_t) + eps_sp
        dir_c = (np.sin(arg) / arg).astype(np.float32)
        exp_arr = (exp_arr * dir_c).astype(np.complex64)

    # Free intermediates
    del dxi, dzi, d2, r, obli_fac, th
    if not is_ffd:
        del sin_t

    spect_valid = np.zeros((n_sampling, n_el, n_tx), dtype=np.complex64)
    has_rx_delay = bool(np.any(rx_delay_arr != 0.0))
    rc_flat = rc_arr.reshape(-1, 1)

    for k in range(n_sampling):
        kw = float(2.0 * np.pi * f[k] / c)
        if k > 0:
            exp_arr *= exp_df

        if is_ffd:
            arg = np.abs(kw * seg_length / 2.0 * sin_t) + eps_sp
            dir_k = (np.sin(arg) / arg).astype(np.float32)
            rp_mono = np.mean(dir_k * exp_arr, axis=-1) if M > 1 else (dir_k * exp_arr)[..., 0]
        else:
            rp_mono = np.mean(exp_arr, axis=-1) if M > 1 else exp_arr[..., 0]

        # Batch transmit delays & apodizations: (n_el, n_tx)
        del_apod = (np.exp(1j * np.float32(kw * c) * delays_mat) * apod_mat).astype(np.complex64)

        # Transmit field at scatterers for ALL n_tx simultaneously: (n_scat, n_tx)
        rp_k = (rp_mono @ del_apod) * (pulse_spect[k] * probe_spect[k])
        if np.any(is_out):
            rp_k[is_out, :] = 0.0

        # Receive backscattered pressure at ALL elements for ALL n_tx: (n_el, n_tx)
        # (rp_mono.T @ (rp_k * rc_flat)) -> shape (n_el, n_tx)
        rx_k = (rp_mono.T @ (rp_k * rc_flat)) * probe_spect[k]
        if has_rx_delay:
            rx_k *= np.exp(1j * np.float32(kw * c) * rx_delay_arr.T)
        spect_valid[k, :, :] = rx_k

    cor_fac = (1.0 if np.isinf(now) else df) * element_width
    spect_valid *= np.float32(cor_fac)

    rf_spectrum = np.zeros((Nf, n_el, n_tx), dtype=np.complex64)
    rf_spectrum[idx_mask, :, :] = spect_valid

    nf = int(math.ceil(fs / 2.0 / fc * (Nf - 1)))
    rf_all = np.fft.irfft(np.conj(rf_spectrum), nf, axis=0)
    rf_all = rf_all[: (nf + 1) // 2, :, :]

    # Apply the same PyMUST tail-zeroing per transmit event
    rel_thresh = 1e-5
    for b in range(n_tx):
        frame = rf_all[:, :, b]
        vmax = float(np.max(np.abs(frame)))
        if vmax > 0:
            rel = np.abs(frame) / vmax
            tmp2 = 0.5 * (1.0 + np.tanh((rel - rel_thresh) / (rel_thresh / 10.0)))
            mask = np.round(tmp2 / (rel_thresh / 10.0)) * (rel_thresh / 10.0)
            rf_all[:, :, b] = frame * mask

    return rf_all


def build_transmit_sequence(
    param: pymust.utils.Param,
    sequence: SequenceMode,
    *,
    n_angles: int = 9,
    max_angle_deg: float = 15.0,
    focus_depth_m: float = 0.055,
    diverging_width_deg: float = 65.0,
    sta_stride: int = 4,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray] | None]:
    """Build standard clinical transmit delay laws using native PyMUST txdelay."""
    n_el = int(param.Nelements)
    delays_list: list[np.ndarray] = []
    angles_deg: list[float] = []
    apod_list: list[np.ndarray] | None = None

    if sequence == "cpwc":
        angles = (
            [0.0]
            if n_angles <= 1
            else np.linspace(-max_angle_deg, max_angle_deg, int(n_angles)).tolist()
        )
        for ang in angles:
            d = pymust.txdelayPlane(param, math.radians(ang))
            delays_list.append(np.asarray(d, dtype=float).reshape(1, -1))
            angles_deg.append(float(ang))
    elif sequence == "diverging":
        angles = (
            [0.0]
            if n_angles <= 1
            else np.linspace(-max_angle_deg, max_angle_deg, int(n_angles)).tolist()
        )
        width_rad = math.radians(diverging_width_deg)
        for ang in angles:
            d = pymust.txdelayCircular(param, math.radians(ang), width_rad)
            delays_list.append(np.asarray(d, dtype=float).reshape(1, -1))
            angles_deg.append(float(ang))
    elif sequence == "focused_scan":
        xe, _, _, _ = param.getElementPositions()
        x_span = float(np.max(xe) - np.min(xe)) * 0.9
        xs_f = (
            [0.0]
            if n_angles <= 1
            else np.linspace(-x_span / 2.0, x_span / 2.0, int(n_angles)).tolist()
        )
        for xf in xs_f:
            d = pymust.txdelayFocused(param, xf, focus_depth_m)
            delays_list.append(np.asarray(d, dtype=float).reshape(1, -1))
            angles_deg.append(float(math.degrees(math.atan2(xf, max(focus_depth_m, 1e-3)))))
    elif sequence == "sta":
        stride = max(int(sta_stride), 1)
        apod_list = []
        for idx in range(0, n_el, stride):
            d = np.full((1, n_el), np.nan, dtype=float)
            d[0, idx] = 0.0
            a = np.zeros(n_el, dtype=float)
            a[idx] = 1.0
            delays_list.append(d)
            apod_list.append(a)
            angles_deg.append(float(idx))
    elif sequence == "single_focused":
        d = pymust.txdelayFocused(param, 0.0, focus_depth_m)
        delays_list.append(np.asarray(d, dtype=float).reshape(1, -1))
        angles_deg.append(0.0)
    else:
        raise ValueError(f"Unsupported sequence mode: {sequence}")

    return delays_list, angles_deg, apod_list


def run_multi_angle_2d(
    x: np.ndarray,
    z: np.ndarray,
    rc: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    param: pymust.utils.Param,
    *,
    sequence: SequenceMode = "cpwc",
    n_angles: int = 9,
    max_angle_deg: float = 15.0,
    focus_depth_m: float = 0.055,
    diverging_width_deg: float = 65.0,
    dynamic_range_db: float = 50.0,
    fnumber: float | None = None,
    interpolation: str = "linear",
    apply_tgc: bool = False,
    use_coherence_weighting: bool = False,
    options: pymust.utils.Options | None = None,
) -> MultiAngleResult:
    """Run a full multi-angle PyMUST acquisition & coherent compounding reconstruction."""
    delays_list, angles_deg, apod_list = build_transmit_sequence(
        param,
        sequence,
        n_angles=n_angles,
        max_angle_deg=max_angle_deg,
        focus_depth_m=focus_depth_m,
        diverging_width_deg=diverging_width_deg,
    )

    rf_stack = simus_batch_2d(
        x, z, rc, delays_list, param, options=options, apod_list=apod_list
    )

    n_tx = rf_stack.shape[2]
    if apply_tgc:
        for b in range(n_tx):
            rf_stack[:, :, b], _ = pymust.tgc(rf_stack[:, :, b])

    iq_frames = [pymust.rf2iq(rf_stack[:, :, b], param) for b in range(n_tx)]
    iq_stack = np.stack(iq_frames, axis=2)

    bf_frames = []
    for b in range(n_tx):
        bp = param.copy()
        bp.TXdelay = delays_list[b]
        bp.fnumber = fnumber
        shape_hint = 1j * np.asarray(iq_frames[b].shape[:2])
        das_m = pymust.dasmtx(shape_hint, x_grid, z_grid, bp, interpolation)
        bf_b = pymust.utils.applyDasMTX(das_m, iq_frames[b], x_grid.shape)
        bf_frames.append(bf_b)

    bf_iq_per_tx = np.stack(bf_frames, axis=2)

    # Coherent compounding across transmit angles/events
    compounded_iq = np.mean(bf_iq_per_tx, axis=2)

    # Angular Coherence Factor (CF): |sum(IQ)|^2 / (N * sum(|IQ|^2)) in [0, 1]
    coh_num = np.abs(np.sum(bf_iq_per_tx, axis=2)) ** 2
    coh_den = max(n_tx, 1) * np.sum(np.abs(bf_iq_per_tx) ** 2, axis=2) + 1e-30
    coherence_map = np.clip(coh_num / coh_den, 0.0, 1.0)

    if use_coherence_weighting and n_tx > 1:
        compounded_iq = compounded_iq * np.sqrt(coherence_map)

    bmode = safe_bmode(compounded_iq, dynamic_range_db)
    return MultiAngleResult(
        rf_stack=rf_stack,
        iq_stack=iq_stack,
        bf_iq_per_tx=bf_iq_per_tx,
        compounded_iq=compounded_iq,
        bmode=bmode,
        coherence_map=coherence_map,
        tx_delays_list=delays_list,
        angles_deg=angles_deg,
    )
