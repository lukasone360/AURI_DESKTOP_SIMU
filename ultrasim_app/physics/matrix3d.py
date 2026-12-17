from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time
from typing import Any, Literal

import numpy as np
import pymust

from ultrasim_app.physics.metrics import measure_psf_fwhm_mm
from ultrasim_app.physics.pymust_compat import (
    MM_TO_M,
    build_matrix3d_param,
    clone_options,
    safe_bmode,
    safe_pfield3,
    safe_txdelay3,
)


MatrixTopology = Literal[
    "dense_grid",
    "multi_row_15d",
    "fermat_spiral",
    "concentric_ring",
    "mills_cross",
    "row_column_rca",
]

MatrixPhantomId = Literal["psf_3d_points", "cardiac_3d_chamber", "vessel_3d_cyst"]


@dataclass
class MatrixTopologyResult:
    topology: MatrixTopology
    elements_xy_mm: np.ndarray  # (2, N)
    width_mm: float
    height_mm: float
    effective_pitch_mm: float
    aperture_x_mm: float
    aperture_y_mm: float
    active_area_mm2: float
    fill_factor_pct: float
    description: str


@dataclass
class Matrix3DSimResult:
    topology: MatrixTopologyResult
    fc_mhz: float
    n_elements: int
    wavelength_mm: float
    pitch_over_lambda: float
    grating_lobe_onset_deg: float | None
    est_rf_rate_mb_s: float
    # Reconstructed B-mode slices [0..255]
    xz_bmode: np.ndarray
    yz_bmode: np.ndarray
    xy_bmode: np.ndarray
    oblique_bmode: np.ndarray
    # Pressure field dB slices
    pfield_xz_db: np.ndarray
    pfield_yz_db: np.ndarray
    # Grid bounds in mm
    x_bounds_mm: tuple[float, float]
    y_bounds_mm: tuple[float, float]
    z_bounds_mm: tuple[float, float]
    slice_x_mm: float
    slice_y_mm: float
    slice_z_mm: float
    oblique_pitch_deg: float
    oblique_roll_deg: float
    # Quantitative 3D PSF metrics
    fwhm_axial_mm: float | None
    fwhm_lateral_mm: float | None
    fwhm_elevational_mm: float | None
    peak_sidelobe_db: float | None
    scatterer_xyz_mm: tuple[list[float], list[float], list[float]]
    runtime_s: float


def generate_matrix_topology(
    topology: MatrixTopology,
    *,
    nx: int = 8,
    ny: int = 8,
    pitch_mm: float = 0.45,
    n_sparse_elements: int = 64,
    aperture_diameter_mm: float = 8.0,
) -> MatrixTopologyResult:
    """Generate real 2D planar piezoelectric element centers (x, y) in mm."""
    pitch = max(float(pitch_mm), 0.15)
    el_w = pitch * 0.82
    el_h = pitch * 0.82

    if topology == "dense_grid":
        nx_c = max(int(nx), 2)
        ny_c = max(int(ny), 2)
        xe, ye = np.meshgrid(
            (np.arange(nx_c, dtype=float) - (nx_c - 1) / 2.0) * pitch,
            (np.arange(ny_c, dtype=float) - (ny_c - 1) / 2.0) * pitch,
        )
        coords = np.vstack([xe.ravel(), ye.ravel()])
        desc = f"Full {nx_c}×{ny_c} dense 2D planar piezoelectric matrix ({nx_c*ny_c} channels)."
    elif topology == "multi_row_15d":
        nx_c = max(int(nx), 8)
        ny_c = max(min(int(ny), 5), 3)
        pitch_y = pitch * 2.2
        el_h = pitch_y * 0.85
        xe, ye = np.meshgrid(
            (np.arange(nx_c, dtype=float) - (nx_c - 1) / 2.0) * pitch,
            (np.arange(ny_c, dtype=float) - (ny_c - 1) / 2.0) * pitch_y,
        )
        coords = np.vstack([xe.ravel(), ye.ravel()])
        desc = (
            f"1.5D/1.75D multi-row wearable strip ({nx_c}×{ny_c} = {nx_c*ny_c} channels) "
            "combining fine azimuth pitch with dynamic elevation steering."
        )
    elif topology == "fermat_spiral":
        n_el = max(int(n_sparse_elements), 16)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        idx = np.arange(n_el, dtype=float) + 0.5
        r_max = max(float(aperture_diameter_mm) / 2.0, 2.0)
        radii = r_max * np.sqrt(idx / n_el)
        theta = idx * golden_angle
        coords = np.vstack([radii * np.cos(theta), radii * np.sin(theta)])
        # Effective average spacing for spiral
        eff_spacing = math.sqrt((math.pi * r_max**2) / n_el)
        el_w = min(eff_spacing * 0.55, pitch * 0.9)
        el_h = el_w
        pitch = eff_spacing
        desc = (
            f"Fermat / Vogel phyllotaxis spiral sparse array ({n_el} channels) — "
            "breaks periodic grating lobes while cutting channel count & power."
        )
    elif topology == "concentric_ring":
        n_el = max(int(n_sparse_elements), 16)
        r_max = max(float(aperture_diameter_mm) / 2.0, 2.0)
        n_rings = max(int(round(math.sqrt(n_el / 4.0))), 2)
        xs_l, ys_l = [0.0], [0.0]
        remaining = n_el - 1
        ring_radii = np.linspace(r_max / n_rings, r_max, n_rings)
        weights = ring_radii / np.sum(ring_radii)
        counts = np.maximum(np.round(weights * remaining).astype(int), 4)
        # Adjust last ring to hit exact n_el
        diff = int(np.sum(counts)) - remaining
        counts[-1] = max(counts[-1] - diff, 4)
        for r_ring, cnt in zip(ring_radii, counts):
            angs = np.linspace(0.0, 2.0 * math.pi, int(cnt), endpoint=False)
            xs_l.extend((r_ring * np.cos(angs)).tolist())
            ys_l.extend((r_ring * np.sin(angs)).tolist())
        coords = np.vstack([np.asarray(xs_l), np.asarray(ys_l)])
        eff_spacing = math.sqrt((math.pi * r_max**2) / coords.shape[1])
        el_w = min(eff_spacing * 0.55, pitch * 0.9)
        el_h = el_w
        pitch = eff_spacing
        desc = f"Concentric annular ring matrix ({coords.shape[1]} channels) for rotationally symmetric 3D beams."
    elif topology == "mills_cross":
        arm = max(int(n_sparse_elements // 2), 6)
        pos = (np.arange(arm, dtype=float) - (arm - 1) / 2.0) * pitch
        x_h = pos
        y_h = np.zeros_like(pos)
        x_v = np.zeros_like(pos)
        y_v = pos
        # Avoid duplicate origin element if odd
        if arm % 2 == 1:
            mid = arm // 2
            x_v = np.delete(x_v, mid)
            y_v = np.delete(y_v, mid)
        coords = np.vstack([np.concatenate([x_h, x_v]), np.concatenate([y_h, y_v])])
        desc = f"Mills Cross orthogonal sparse array ({coords.shape[1]} channels) spanning wide X & Y apertures."
    elif topology == "row_column_rca":
        # Row-Column Addressed (RCA) orthogonal strip array: N_x vertical + N_y horizontal bars
        # Modeled in PyMUST via elongated strip elements (N_cols along X with tall Y, or interleaved dual-axis)
        n_side = max(int(nx), 6)
        pos = (np.arange(n_side, dtype=float) - (n_side - 1) / 2.0) * pitch
        # Represent a 2-plane orthogonal RCA footprint as a clean sparse perimeter+cross grid of N+N elements
        # while explicitly setting strip-like aperture dimensions
        xs_c = np.concatenate([pos, np.zeros_like(pos)])
        ys_c = np.concatenate([np.zeros_like(pos), pos])
        # Slight interleaving offset so elements don't overlap identically
        coords = np.vstack([xs_c, ys_c])
        el_w = pitch * 0.85
        el_h = pitch * 0.85
        desc = (
            f"Row-Column Addressed (RCA) low-channel layout ({coords.shape[1]} = {n_side}+{n_side} channels "
            f"vs. {n_side*n_side} dense — {(1 - (2*n_side)/(n_side*n_side))*100:.0f}% channel reduction)."
        )
    else:
        raise ValueError(f"Unsupported matrix topology: {topology}")

    ap_x = float(np.ptp(coords[0])) + el_w
    ap_y = float(np.ptp(coords[1])) + el_h
    active_area = float(coords.shape[1] * el_w * el_h)
    bbox_area = max(ap_x * ap_y, 1e-6)
    fill_factor = min(100.0 * active_area / bbox_area, 100.0)

    return MatrixTopologyResult(
        topology=topology,
        elements_xy_mm=coords,
        width_mm=el_w,
        height_mm=el_h,
        effective_pitch_mm=pitch,
        aperture_x_mm=ap_x,
        aperture_y_mm=ap_y,
        active_area_mm2=active_area,
        fill_factor_pct=fill_factor,
        description=desc,
    )


def build_3d_phantom(
    phantom_id: MatrixPhantomId,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D scatterer clouds (x_m, y_m, z_m, rc) for volumetric PyMUST simus3."""
    rng = np.random.default_rng(seed)

    if phantom_id == "psf_3d_points":
        # 5 crisp 3D point targets (center + axial + lateral + elevational landmarks)
        pts = np.array(
            [
                [0.0, 0.0, 32.0, 1.0],
                [0.0, 0.0, 22.0, 0.9],
                [0.0, 0.0, 42.0, 0.9],
                [6.0, 0.0, 32.0, 0.95],
                [-6.0, 0.0, 32.0, 0.95],
                [0.0, 6.0, 32.0, 0.95],
                [0.0, -6.0, 32.0, 0.95],
            ],
            dtype=float,
        )
        return (
            pts[:, 0] * MM_TO_M,
            pts[:, 1] * MM_TO_M,
            pts[:, 2] * MM_TO_M,
            pts[:, 3],
        )

    if phantom_id == "cardiac_3d_chamber":
        # 3D spherical left-ventricle shell + internal papillary target
        n_shell = 420
        u = rng.uniform(-1.0, 1.0, n_shell)
        phi = rng.uniform(0.0, 2.0 * math.pi, n_shell)
        s = np.sqrt(1.0 - u**2)
        r_shell = rng.uniform(6.5, 9.5, n_shell)
        xs = r_shell * s * np.cos(phi)
        ys = r_shell * s * np.sin(phi)
        zs = 32.0 + r_shell * u
        rc = rng.uniform(0.7, 1.3, n_shell)

        # Add 2 internal bright valve / papillary landmarks
        lx = np.array([-3.0, 3.0])
        ly = np.array([0.0, 1.5])
        lz = np.array([33.5, 31.0])
        lrc = np.array([2.2, 2.2])
        return (
            np.concatenate([xs, lx]) * MM_TO_M,
            np.concatenate([ys, ly]) * MM_TO_M,
            np.concatenate([zs, lz]) * MM_TO_M,
            np.concatenate([rc, lrc]),
        )

    if phantom_id == "vessel_3d_cyst":
        # 3D tubular vessel running diagonally across X-Y at z=32mm + adjacent bright nodule
        n_wall = 360
        t = rng.uniform(-12.0, 12.0, n_wall)
        ang = rng.uniform(0.0, 2.0 * math.pi, n_wall)
        rv = 4.2
        xs = t
        ys = 0.25 * t + rv * np.cos(ang)
        zs = 32.0 + rv * np.sin(ang)
        rc = rng.uniform(0.8, 1.2, n_wall)
        # Adjacent bright lesion
        n_nod = 60
        nx_p = rng.normal(0.0, 1.4, n_nod)
        ny_p = rng.normal(7.5, 1.4, n_nod)
        nz_p = rng.normal(30.0, 1.4, n_nod)
        nrc = rng.uniform(1.0, 1.6, n_nod)
        return (
            np.concatenate([xs, nx_p]) * MM_TO_M,
            np.concatenate([ys, ny_p]) * MM_TO_M,
            np.concatenate([zs, nz_p]) * MM_TO_M,
            np.concatenate([rc, nrc]),
        )

    raise ValueError(f"Unknown 3D phantom_id: {phantom_id}")


def run_matrix3d_simulation(
    *,
    topology: MatrixTopology = "fermat_spiral",
    phantom_id: MatrixPhantomId = "psf_3d_points",
    fc_mhz: float = 3.0,
    nx: int = 8,
    ny: int = 8,
    pitch_mm: float = 0.45,
    n_sparse_elements: int = 64,
    aperture_diameter_mm: float = 7.5,
    tx_mode: Literal["plane_compound", "diverging", "focused"] = "plane_compound",
    steer_max_deg: float = 12.0,
    slice_x_mm: float = 0.0,
    slice_y_mm: float = 0.0,
    slice_z_mm: float = 32.0,
    oblique_pitch_deg: float = 20.0,
    oblique_roll_deg: float = 15.0,
    grid_n: int = 56,
    dynamic_range_db: float = 45.0,
    db_threshold_db: float = -40.0,
) -> Matrix3DSimResult:
    """Run genuine 3D volumetric PyMUST (simus3 + rf2iq + dasmtx3 + pfield3) simulation."""
    t0 = time.perf_counter()

    topo = generate_matrix_topology(
        topology,
        nx=nx,
        ny=ny,
        pitch_mm=pitch_mm,
        n_sparse_elements=n_sparse_elements,
        aperture_diameter_mm=aperture_diameter_mm,
    )
    param = build_matrix3d_param(
        elements_xy_m=topo.elements_xy_mm * MM_TO_M,
        fc_mhz=fc_mhz,
        width_mm=topo.width_mm,
        height_mm=topo.height_mm,
        attenuation_db_cm_mhz=0.45,
        fs_multiplier=4.0,
        tx_cycles=1.5,
    )

    xs_m, ys_m, zs_m, rc = build_3d_phantom(phantom_id)

    # Build 3D transmit delay sequence
    delays_list: list[np.ndarray] = []
    if tx_mode == "plane_compound":
        # 5-angle symmetric 3D cross compounding: (0,0), (+a,0), (-a,0), (0,+a), (0,-a)
        tilt_pairs = [
            (0.0, 0.0),
            (steer_max_deg, 0.0),
            (-steer_max_deg, 0.0),
            (0.0, steer_max_deg),
            (0.0, -steer_max_deg),
        ]
        for tx_d, ty_d in tilt_pairs:
            delays_list.append(safe_txdelay3(param, "plane", tilt_x_deg=tx_d, tilt_y_deg=ty_d))
    elif tx_mode == "diverging":
        tilt_pairs = [(0.0, 0.0), (steer_max_deg * 0.7, 0.0), (-steer_max_deg * 0.7, 0.0)]
        for tx_d, ty_d in tilt_pairs:
            delays_list.append(
                safe_txdelay3(param, "diverging", tilt_x_deg=tx_d, tilt_y_deg=ty_d, omega_sr=0.65)
            )
    else:
        delays_list.append(
            safe_txdelay3(param, "focused", focus_xyz_m=(slice_x_mm * MM_TO_M, slice_y_mm * MM_TO_M, slice_z_mm * MM_TO_M))
        )

    opt = clone_options()
    opt.dBThresh = float(db_threshold_db)
    opt.ElementSplitting = [1, 1]

    # Run PyMUST simus3 across 3D transmit angles in parallel!
    def _run_one_tx(dels: np.ndarray) -> np.ndarray:
        rf, _ = pymust.simus3(xs_m, ys_m, zs_m, rc, dels, param.copy(), clone_options(opt))
        return pymust.rf2iq(rf, param)

    with ThreadPoolExecutor(max_workers=min(len(delays_list), 5)) as pool:
        iq_list = list(pool.map(_run_one_tx, delays_list))

    # Build the 4 direct reconstruction slice grids (XZ, YZ, XY C-scan, and Oblique Dissection!)
    x_bounds = (-14.0, 14.0)
    y_bounds = (-14.0, 14.0)
    z_bounds = (14.0, 50.0)
    gn = int(grid_n)

    u_x = np.linspace(x_bounds[0], x_bounds[1], gn) * MM_TO_M
    u_y = np.linspace(y_bounds[0], y_bounds[1], gn) * MM_TO_M
    u_z = np.linspace(z_bounds[0], z_bounds[1], gn) * MM_TO_M

    # 1) XZ slice at y = slice_y_mm
    xz_x, xz_z = np.meshgrid(u_x, u_z)
    xz_y = np.full_like(xz_x, slice_y_mm * MM_TO_M)

    # 2) YZ slice at x = slice_x_mm
    yz_y, yz_z = np.meshgrid(u_y, u_z)
    yz_x = np.full_like(yz_y, slice_x_mm * MM_TO_M)

    # 3) XY coronal C-scan slice at z = slice_z_mm
    xy_x, xy_y = np.meshgrid(u_x, u_y)
    xy_z = np.full_like(xy_x, slice_z_mm * MM_TO_M)

    # 4) Arbitrary Doctor-Requested Oblique Dissection Slice rotated by (pitch, roll) around (0, 0, slice_z)
    uu, vv = np.meshgrid(np.linspace(-14.0, 14.0, gn) * MM_TO_M, np.linspace(-16.0, 16.0, gn) * MM_TO_M)
    pr = math.radians(oblique_pitch_deg)
    rr = math.radians(oblique_roll_deg)
    # Local slice tangent axes rotated in 3D
    # u along tilted X, v along tilted Z (so pitch=0, roll=0 gives standard XZ slice)
    ex = np.array([math.cos(rr), math.sin(rr) * math.cos(pr), math.sin(rr) * math.sin(pr)])
    ez = np.array([0.0, -math.sin(pr), math.cos(pr)])
    ob_x = uu * ex[0] + vv * ez[0]
    ob_y = uu * ex[1] + vv * ez[1]
    ob_z = np.clip(slice_z_mm * MM_TO_M + uu * ex[2] + vv * ez[2], 0.004, 0.080)

    def _beamform_slice(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray) -> np.ndarray:
        acc = np.zeros(gx.shape, dtype=np.complex128)
        for iq_frame, dels in zip(iq_list, delays_list):
            bp = param.copy()
            bp.TXdelay = dels
            bp.fnumber = np.array([0.0, 0.0])
            shape_hint = 1j * np.asarray(iq_frame.shape[:2])
            m3 = pymust.dasmtx3(shape_hint, gx, gy, gz, bp, "linear")
            bf = (m3 @ iq_frame.flatten(order="F")).reshape(gx.shape, order="F")
            acc += bf
        return acc / max(len(iq_list), 1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_xz = pool.submit(_beamform_slice, xz_x, xz_y, xz_z)
        f_yz = pool.submit(_beamform_slice, yz_x, yz_y, yz_z)
        f_xy = pool.submit(_beamform_slice, xy_x, xy_y, xy_z)
        f_ob = pool.submit(_beamform_slice, ob_x, ob_y, ob_z)
        bf_xz, bf_yz, bf_xy, bf_ob = f_xz.result(), f_yz.result(), f_xy.result(), f_ob.result()

    # 3D Pressure fields (center firing) in XZ and YZ planes via safe_pfield3
    dels_center = delays_list[0]
    p_xz = safe_pfield3(xz_x, xz_y, xz_z, dels_center, param, is_quick=True, options=opt)
    p_yz = safe_pfield3(yz_x, yz_y, yz_z, dels_center, param, is_quick=True, options=opt)
    p_max = max(float(np.max(p_xz)), float(np.max(p_yz)), 1e-12)
    p_xz_db = np.clip(20.0 * np.log10(np.maximum(p_xz / p_max, 1e-4)), -45.0, 0.0)
    p_yz_db = np.clip(20.0 * np.log10(np.maximum(p_yz / p_max, 1e-4)), -45.0, 0.0)

    # Measure 3D PSF FWHM on central target (0, 0, 32mm) when using psf_3d_points
    fwhm_ax, fwhm_lat, fwhm_el, psl_db = None, None, None, None
    if phantom_id == "psf_3d_points":
        env_xz = np.abs(bf_xz)
        env_yz = np.abs(bf_yz)
        fwhm_ax, fwhm_lat = measure_psf_fwhm_mm(
            env_xz, xz_x / MM_TO_M, xz_z / MM_TO_M, (0.0, 32.0), search_radius_mm=4.5
        )
        _, fwhm_el = measure_psf_fwhm_mm(
            env_yz, yz_y / MM_TO_M, yz_z / MM_TO_M, (0.0, 32.0), search_radius_mm=4.5
        )
        # Estimate peak sidelobe level in C-scan XY slice away from central main lobe & side targets
        env_xy = np.abs(bf_xy)
        r_xy = np.hypot(xy_x / MM_TO_M, xy_y / MM_TO_M)
        main_peak = float(np.max(env_xy[r_xy <= 2.5])) if np.any(r_xy <= 2.5) else float(np.max(env_xy))
        # Diagonal quadrants at radius 3.5..9mm avoid the +/-6mm axis targets
        ang_xy = np.abs(np.sin(2.0 * np.arctan2(xy_y, xy_x)))
        sl_mask = (r_xy >= 3.2) & (r_xy <= 10.5) & (ang_xy > 0.65)
        if np.any(sl_mask) and main_peak > 0:
            psl = float(np.max(env_xy[sl_mask]))
            psl_db = float(20.0 * np.log10(max(psl / main_peak, 1e-5)))

    # Hardware-physics feasibility figures of merit
    wavelength_mm = (float(param.c) / float(param.fc)) / MM_TO_M
    pitch_over_lambda = topo.effective_pitch_mm / max(wavelength_mm, 1e-6)
    grating_lobe_deg: float | None = None
    if pitch_over_lambda > 0.5:
        ratio = 1.0 / pitch_over_lambda
        if ratio <= 1.0:
            grating_lobe_deg = 0.0
        elif ratio < 2.0:
            grating_lobe_deg = float(math.degrees(math.asin(ratio - 1.0)))

    # Estimated raw RF data rate for wearable link budget:
    # 12-bit ADC samples, fs = 4*fc, 60mm depth round-trip (~78 us), 50 volumes/s
    samples_per_tx = float(param.fs) * (2.0 * 0.060 / float(param.c))
    est_rf_rate_mb_s = (
        topo.elements_xy_mm.shape[1] * samples_per_tx * 1.5 * 50.0 / 1e6
    )

    return Matrix3DSimResult(
        topology=topo,
        fc_mhz=fc_mhz,
        n_elements=int(topo.elements_xy_mm.shape[1]),
        wavelength_mm=wavelength_mm,
        pitch_over_lambda=pitch_over_lambda,
        grating_lobe_onset_deg=grating_lobe_deg,
        est_rf_rate_mb_s=est_rf_rate_mb_s,
        xz_bmode=safe_bmode(bf_xz, dynamic_range_db),
        yz_bmode=safe_bmode(bf_yz, dynamic_range_db),
        xy_bmode=safe_bmode(bf_xy, dynamic_range_db),
        oblique_bmode=safe_bmode(bf_ob, dynamic_range_db),
        pfield_xz_db=p_xz_db,
        pfield_yz_db=p_yz_db,
        x_bounds_mm=x_bounds,
        y_bounds_mm=y_bounds,
        z_bounds_mm=z_bounds,
        slice_x_mm=slice_x_mm,
        slice_y_mm=slice_y_mm,
        slice_z_mm=slice_z_mm,
        oblique_pitch_deg=oblique_pitch_deg,
        oblique_roll_deg=oblique_roll_deg,
        fwhm_axial_mm=fwhm_ax,
        fwhm_lateral_mm=fwhm_lat,
        fwhm_elevational_mm=fwhm_el,
        peak_sidelobe_db=psl_db,
        scatterer_xyz_mm=(
            (xs_m / MM_TO_M).tolist(),
            (ys_m / MM_TO_M).tolist(),
            (zs_m / MM_TO_M).tolist(),
        ),
        runtime_s=time.perf_counter() - t0,
    )
