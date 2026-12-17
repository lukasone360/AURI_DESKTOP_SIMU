from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import time
from typing import Any, Literal

import numpy as np
import pymust

from ultrasim_app.physics.accelerated import SequenceMode, run_multi_angle_2d
from ultrasim_app.physics.metrics import (
    ImageQualityMetrics,
    SegmentationResult,
    evaluate_image_quality,
)
from ultrasim_app.physics.phantoms import (
    AnatomicalPhantom2D,
    MM_TO_M,
    ray_ellipse_chord_length_m,
)
from ultrasim_app.physics.pymust_compat import (
    build_linear_or_convex_param,
    clone_options,
    safe_bmode,
)


FusionMode = Literal["incoherent_rms", "weighted_snr", "coherent"]


@dataclass
class PodSpec:
    """Single ultrasound transducer pod mounted on the Auri belt with micro-motors."""

    pod_id: int
    arc_angle_deg: float  # Position along torso contour (0 = anterior center)
    motor_tilt_deg: float = 0.0  # Micro-motor gimbal tilt adjustment
    motor_shift_mm: float = 0.0  # Micro-motor tangential slide along belt
    motor_depth_mm: float = 0.0  # Micro-motor radial contact offset
    fc_mhz: float = 3.0
    nelements: int = 48
    pitch_mm: float = 0.32
    width_mm: float = 0.27
    bandwidth_pct: float = 78.0
    attenuation_db_cm_mhz: float = 0.45
    sequence: SequenceMode = "diverging"
    n_angles: int = 7
    max_angle_deg: float = 16.0
    diverging_width_deg: float = 68.0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "arc_angle_deg": round(self.arc_angle_deg, 2),
            "motor_tilt_deg": round(self.motor_tilt_deg, 2),
            "motor_shift_mm": round(self.motor_shift_mm, 2),
            "motor_depth_mm": round(self.motor_depth_mm, 2),
            "fc_mhz": self.fc_mhz,
            "nelements": self.nelements,
            "pitch_mm": self.pitch_mm,
            "sequence": self.sequence,
            "n_angles": self.n_angles,
            "enabled": self.enabled,
        }


@dataclass
class PodPose2D:
    """Resolved physical pose of a belt pod in global torso coordinates (mm)."""

    pod_id: int
    cx_mm: float
    cz_mm: float
    aim_angle_deg: float  # 0 = straight down (+z); positive tilts toward -x
    ux: tuple[float, float]  # tangent unit vector (pod +x)
    uz: tuple[float, float]  # normal unit vector (pod +z, into body)
    aperture_mm: float
    element_x_mm: list[float]
    element_z_mm: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "cx_mm": round(self.cx_mm, 2),
            "cz_mm": round(self.cz_mm, 2),
            "aim_angle_deg": round(self.aim_angle_deg, 2),
            "ux": [round(self.ux[0], 4), round(self.ux[1], 4)],
            "uz": [round(self.uz[0], 4), round(self.uz[1], 4)],
            "aperture_mm": round(self.aperture_mm, 2),
            "element_x_mm": [round(v, 2) for v in self.element_x_mm],
            "element_z_mm": [round(v, 2) for v in self.element_z_mm],
        }


@dataclass
class PodSimResult:
    pod_spec: PodSpec
    pose: PodPose2D
    bf_iq: np.ndarray  # (nz, nx) complex IQ on global grid
    envelope: np.ndarray  # (nz, nx)
    bmode: np.ndarray  # (nz, nx)
    fov_weight: np.ndarray  # (nz, nx) in [0, 1]
    coherence: np.ndarray  # (nz, nx) in [0, 1]
    rib_shadow_fraction: float  # fraction of target shadowed for this pod
    runtime_s: float


@dataclass
class BeltComparisonResult:
    """Complete apples-to-apples Handheld Probe vs. Auri Belt comparison."""

    phantom: AnatomicalPhantom2D
    x_grid_mm: np.ndarray
    z_grid_mm: np.ndarray
    handheld_bmode: np.ndarray
    handheld_envelope: np.ndarray
    handheld_pose: PodPose2D
    handheld_metrics: ImageQualityMetrics
    handheld_seg: SegmentationResult
    belt_bmode: np.ndarray
    belt_envelope: np.ndarray
    belt_coverage_map: np.ndarray  # (nz, nx) effective angular coverage count
    belt_metrics: ImageQualityMetrics
    belt_seg: SegmentationResult
    pod_results: list[PodSimResult]
    fusion_mode: FusionMode
    total_runtime_s: float


def resolve_pod_pose(
    pod: PodSpec,
    body_radius_mm: float,
    jitter_xy_mm: tuple[float, float] = (0.0, 0.0),
    jitter_deg: float = 0.0,
) -> PodPose2D:
    """Compute exact global SE(2) pose of a pod on the curved abdominal/thoracic belt."""
    R = max(float(body_radius_mm), 40.0)
    arc_rad = math.radians(pod.arc_angle_deg) + (pod.motor_shift_mm / R)

    # Skin contact point on curved torso arc centered at (0, R)
    px = R * math.sin(arc_rad)
    pz = R * (1.0 - math.cos(arc_rad))

    # Inward surface normal at contact point
    nx = -math.sin(arc_rad)
    nz = math.cos(arc_rad)

    # Apply radial motor contact offset + optional mechanical registration jitter
    cx = px + pod.motor_depth_mm * nx + jitter_xy_mm[0]
    cz = pz + pod.motor_depth_mm * nz + jitter_xy_mm[1]

    # Final aiming angle = skin normal angle + micro-motor gimbal tilt
    phi = arc_rad + math.radians(pod.motor_tilt_deg + jitter_deg)
    ux = (math.cos(phi), math.sin(phi))
    uz = (-math.sin(phi), math.cos(phi))

    n_el = int(pod.nelements)
    local_xe = (np.arange(n_el, dtype=float) - (n_el - 1) / 2.0) * pod.pitch_mm
    el_x = (cx + local_xe * ux[0]).tolist()
    el_z = (cz + local_xe * ux[1]).tolist()
    aperture_mm = float(max(n_el - 1, 1) * pod.pitch_mm + pod.width_mm)

    return PodPose2D(
        pod_id=pod.pod_id,
        cx_mm=cx,
        cz_mm=cz,
        aim_angle_deg=math.degrees(phi),
        ux=ux,
        uz=uz,
        aperture_mm=aperture_mm,
        element_x_mm=el_x,
        element_z_mm=el_z,
    )


def build_default_belt_pods(
    *,
    n_pods: int = 5,
    arc_span_deg: float = 68.0,
    fc_mhz: float = 3.0,
    nelements: int = 48,
    pitch_mm: float = 0.32,
    sequence: SequenceMode = "diverging",
    n_angles: int = 7,
    target_cx_mm: float = 0.0,
    target_cz_mm: float = 62.0,
    body_radius_mm: float = 150.0,
    auto_aim_at_target: bool = True,
    heterogeneous_freq: bool = False,
) -> list[PodSpec]:
    """Build evenly spaced pods along the belt arc, optionally pre-aimed at target depth."""
    angles = (
        [0.0]
        if n_pods <= 1
        else np.linspace(-arc_span_deg / 2.0, arc_span_deg / 2.0, int(n_pods)).tolist()
    )
    pods: list[PodSpec] = []
    for idx, arc_deg in enumerate(angles):
        # Compute motor gimbal tilt so pod points squarely at the requested target dissection center
        motor_tilt = 0.0
        if auto_aim_at_target:
            R = max(body_radius_mm, 40.0)
            ar = math.radians(arc_deg)
            px = R * math.sin(ar)
            pz = R * (1.0 - math.cos(ar))
            # Desired uz vector points from (px, pz) -> (target_cx, target_cz)
            vx = target_cx_mm - px
            vz = target_cz_mm - pz
            desired_phi = math.atan2(-vx, max(vz, 1e-3))
            motor_tilt = float(np.clip(math.degrees(desired_phi - ar), -28.0, 28.0))

        pod_fc = fc_mhz
        if heterogeneous_freq and n_pods >= 3:
            # Outer flank pods use slightly lower frequency for deeper oblique penetration;
            # central pod uses higher frequency for finer detail
            edge_frac = abs(arc_deg) / max(arc_span_deg / 2.0, 1.0)
            pod_fc = round(fc_mhz * (1.15 - 0.30 * edge_frac), 2)

        pods.append(
            PodSpec(
                pod_id=idx,
                arc_angle_deg=float(arc_deg),
                motor_tilt_deg=round(motor_tilt, 2),
                fc_mhz=pod_fc,
                nelements=nelements,
                pitch_mm=pitch_mm,
                width_mm=round(pitch_mm * 0.85, 4),
                sequence=sequence,
                n_angles=n_angles,
            )
        )
    return pods


def _compute_occlusion_transmission(
    pose: PodPose2D,
    xs_m: np.ndarray,
    zs_m: np.ndarray,
    phantom: AnatomicalPhantom2D,
    fc_mhz: float,
) -> np.ndarray:
    """Two-way acoustic transmission factor [0..1] through ribs/gas for a given pod pose."""
    if not phantom.occluders:
        return np.ones_like(xs_m, dtype=float)
    p0_x = pose.cx_mm * MM_TO_M
    p0_z = pose.cz_mm * MM_TO_M
    total_db_loss = np.zeros_like(xs_m, dtype=float)
    for occ in phantom.occluders:
        chord_m = ray_ellipse_chord_length_m(p0_x, p0_z, xs_m, zs_m, occ)
        # Only attenuate rays that actually traverse > 1.2 mm of bone/gas
        # (so anterior rib cortex scatterers at the entry boundary remain bright!)
        effective_cm = np.maximum(chord_m - 0.0012, 0.0) * 100.0
        total_db_loss += 2.0 * occ.extra_attenuation_db_cm_mhz * fc_mhz * effective_cm
    return np.power(10.0, -np.clip(total_db_loss, 0.0, 80.0) / 20.0)


def simulate_pod_on_global_grid(
    pod: PodSpec,
    phantom: AnatomicalPhantom2D,
    x_grid_mm: np.ndarray,
    z_grid_mm: np.ndarray,
    *,
    dynamic_range_db: float = 50.0,
    db_threshold_db: float = -45.0,
    pose_jitter_xy_mm: tuple[float, float] = (0.0, 0.0),
    pose_jitter_deg: float = 0.0,
) -> PodSimResult:
    """Run exact PyMUST physics for a single belt pod reconstructed onto the global grid."""
    t0 = time.perf_counter()
    pose = resolve_pod_pose(
        pod,
        phantom.body_radius_mm,
        jitter_xy_mm=pose_jitter_xy_mm,
        jitter_deg=pose_jitter_deg,
    )

    # World -> Pod local frame transform (exact Euclidean invariance of wave equation)
    p0_x = pose.cx_mm * MM_TO_M
    p0_z = pose.cz_mm * MM_TO_M
    ux0, ux1 = pose.ux
    uz0, uz1 = pose.uz

    dx_s = phantom.xs_m - p0_x
    dz_s = phantom.zs_m - p0_z
    xs_loc = dx_s * ux0 + dz_s * ux1
    zs_loc = dx_s * uz0 + dz_s * uz1

    # Physical two-way attenuation through any ribs/occluders along this pod's line of sight
    trans = _compute_occlusion_transmission(pose, phantom.xs_m, phantom.zs_m, phantom, pod.fc_mhz)
    rc_eff = phantom.rc * trans

    # Estimate how much of the target organ is shadowed from this pod's vantage point
    tgt_x = phantom.target.cx_mm * MM_TO_M
    tgt_z = phantom.target.cz_mm * MM_TO_M
    tgt_r = phantom.target.outer_rx_mm * MM_TO_M
    in_tgt = np.hypot(phantom.xs_m - tgt_x, phantom.zs_m - tgt_z) <= tgt_r
    rib_shadow_frac = float(np.mean(trans[in_tgt] < 0.35)) if np.any(in_tgt) else 0.0

    # Keep only scatterers in front of the pod face & within reasonable lateral cone
    valid_s = (zs_loc > 0.004) & (np.abs(xs_loc) < (zs_loc * 1.45 + 0.025))
    if not np.any(valid_s):
        zeros = np.zeros_like(x_grid_mm, dtype=float)
        return PodSimResult(
            pod_spec=pod,
            pose=pose,
            bf_iq=zeros.astype(np.complex64),
            envelope=zeros,
            bmode=zeros,
            fov_weight=zeros,
            coherence=zeros,
            rib_shadow_fraction=1.0,
            runtime_s=time.perf_counter() - t0,
        )

    xs_loc = xs_loc[valid_s]
    zs_loc = zs_loc[valid_s]
    rc_eff = rc_eff[valid_s]

    # Transform global reconstruction grid into pod local coordinates
    xg_m = x_grid_mm * MM_TO_M
    zg_m = z_grid_mm * MM_TO_M
    dx_g = xg_m - p0_x
    dz_g = zg_m - p0_z
    xg_loc = dx_g * ux0 + dz_g * ux1
    zg_loc = dx_g * uz0 + dz_g * uz1

    # Compute smooth physical FOV weight (elements radiate into z_loc > 0 within angular sector)
    # Soft cosine^2 roll-off near sector boundary matches finite aperture/baffle directivity
    sector_half_rad = math.radians(
        max(pod.diverging_width_deg * 0.55 if pod.sequence == "diverging" else 34.0, 26.0)
    )
    ang_g = np.arctan2(np.abs(xg_loc), np.maximum(zg_loc, 1e-4))
    in_front = zg_loc > 0.006
    fov_weight = np.where(
        in_front,
        np.clip(1.0 - np.maximum(ang_g - sector_half_rad * 0.72, 0.0) / (sector_half_rad * 0.45), 0.0, 1.0) ** 2,
        0.0,
    )
    # Clamp zg_loc >= 2mm when passing to dasmtx so out-of-view pixels don't error
    zg_loc_safe = np.maximum(zg_loc, 0.002)

    param = build_linear_or_convex_param(
        fc_mhz=pod.fc_mhz,
        nelements=pod.nelements,
        pitch_mm=pod.pitch_mm,
        width_mm=pod.width_mm,
        bandwidth_pct=pod.bandwidth_pct,
        attenuation_db_cm_mhz=pod.attenuation_db_cm_mhz,
        fs_multiplier=4.0,
        tx_cycles=1.5,
    )
    opt = clone_options()
    opt.dBThresh = float(db_threshold_db)

    res = run_multi_angle_2d(
        xs_loc,
        zs_loc,
        rc_eff,
        xg_loc,
        zg_loc_safe,
        param,
        sequence=pod.sequence,
        n_angles=pod.n_angles,
        max_angle_deg=pod.max_angle_deg,
        diverging_width_deg=pod.diverging_width_deg,
        dynamic_range_db=dynamic_range_db,
        fnumber=None,
        apply_tgc=False,
        options=opt,
    )

    bf_iq = res.compounded_iq * fov_weight
    # Depth-compensated envelope (physical cylindrical spreading sqrt(r) + attenuation compensation
    # purely from known medium parameters alpha & distance z_loc so deep pods match shallow pods)
    r_m = np.hypot(xg_loc, zg_loc_safe)
    att_comp = np.power(10.0, (pod.attenuation_db_cm_mhz * pod.fc_mhz * (2.0 * r_m * 100.0)) / 20.0)
    spread_comp = np.sqrt(np.maximum(r_m / 0.05, 0.25))
    # Cap compensation to prevent amplifying deep noise floor
    gain_comp = np.minimum(att_comp * spread_comp, 18.0)
    bf_iq_comp = bf_iq * gain_comp

    env = np.abs(bf_iq_comp)
    bmode = safe_bmode(bf_iq_comp, dynamic_range_db)

    return PodSimResult(
        pod_spec=pod,
        pose=pose,
        bf_iq=bf_iq_comp,
        envelope=env,
        bmode=bmode,
        fov_weight=fov_weight,
        coherence=res.coherence_map * (fov_weight > 0.05),
        rib_shadow_fraction=rib_shadow_frac,
        runtime_s=time.perf_counter() - t0,
    )


def fuse_pod_results(
    pod_results: list[PodSimResult],
    fusion_mode: FusionMode = "weighted_snr",
    dynamic_range_db: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse multi-perspective PyMUST pod reconstructions onto the global grid.

    Returns (fused_envelope, fused_bmode, effective_coverage_map).
    """
    if not pod_results:
        raise ValueError("No pod results to fuse.")

    # Normalize each pod's global scale so heterogeneous-frequency pods contribute equally
    norm_iqs = []
    norm_envs = []
    weights = []
    for pr in pod_results:
        scale = float(np.percentile(pr.envelope[pr.fov_weight > 0.2], 99.0)) if np.any(pr.fov_weight > 0.2) else float(np.max(pr.envelope))
        scale = max(scale, 1e-12)
        iq_n = pr.bf_iq / scale
        env_n = pr.envelope / scale
        norm_iqs.append(iq_n)
        norm_envs.append(env_n)
        weights.append(pr.fov_weight)

    w_stack = np.stack(weights, axis=2)  # (nz, nx, M)
    env_stack = np.stack(norm_envs, axis=2)
    iq_stack = np.stack(norm_iqs, axis=2)
    coverage = np.sum(w_stack, axis=2)

    if fusion_mode == "coherent":
        # Phase-coherent multi-aperture synthetic summation
        num = np.sum(iq_stack * w_stack, axis=2)
        den = np.maximum(coverage, 1e-3)
        fused_env = np.abs(num / den)
    elif fusion_mode == "incoherent_rms":
        # Classical spatial compounding (RMS envelope across perspectives)
        num = np.sum((env_stack**2) * w_stack, axis=2)
        den = np.maximum(coverage, 1e-3)
        fused_env = np.sqrt(num / den)
    elif fusion_mode == "weighted_snr":
        # Adaptive acoustic-window fusion: pods with clean unshadowed echoes at pixel (x,z)
        # automatically receive higher weight than pods blocked by a rib shadow!
        # Uses local smoothed acoustic energy + FOV weight (100% label-free from RF/IQ).
        from scipy import ndimage

        local_energy = np.stack(
            [ndimage.gaussian_filter(e**2, sigma=2.5) for e in norm_envs], axis=2
        )
        # Floor prevents completely zeroing quiet anechoic cavities while suppressing shadowed pods
        e_floor = float(np.percentile(local_energy, 35)) + 1e-6
        w_adapt = w_stack * (local_energy + 0.15 * e_floor)
        num = np.sum((env_stack**2) * w_adapt, axis=2)
        den = np.maximum(np.sum(w_adapt, axis=2), 1e-9)
        fused_env = np.sqrt(num / den)
    else:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

    fused_bmode = safe_bmode(fused_env, dynamic_range_db)
    return fused_env, fused_bmode, coverage


def run_handheld_vs_belt_comparison(
    phantom: AnatomicalPhantom2D,
    *,
    pods: list[PodSpec] | None = None,
    n_pods: int = 5,
    arc_span_deg: float | None = None,
    fc_mhz: float | None = None,
    nelements: int = 48,
    sequence: SequenceMode = "diverging",
    n_angles: int = 7,
    fusion_mode: FusionMode = "weighted_snr",
    pose_jitter_mm: float = 0.0,
    heterogeneous_freq: bool = False,
    dynamic_range_db: float = 48.0,
    nx: int = 160,
    nz: int = 160,
    db_threshold_db: float = -45.0,
    seed: int = 42,
) -> BeltComparisonResult:
    """Run apples-to-apples PyMUST comparison: Best Single Handheld Probe vs. Auri Belt."""
    t_start = time.perf_counter()

    fc = float(fc_mhz if fc_mhz is not None else phantom.recommended_fc_mhz)
    arc = float(arc_span_deg if arc_span_deg is not None else phantom.recommended_belt_arc_deg)

    xmin, xmax, zmin, zmax = phantom.default_grid_bounds_mm
    x_axis = np.linspace(xmin, xmax, int(nx))
    z_axis = np.linspace(zmin, zmax, int(nz))
    x_grid_mm, z_grid_mm = np.meshgrid(x_axis, z_axis)

    if pods is None:
        pods = build_default_belt_pods(
            n_pods=n_pods,
            arc_span_deg=arc,
            fc_mhz=fc,
            nelements=nelements,
            sequence=sequence,
            n_angles=n_angles,
            target_cx_mm=phantom.target.cx_mm,
            target_cz_mm=phantom.target.cz_mm,
            body_radius_mm=phantom.body_radius_mm,
            auto_aim_at_target=True,
            heterogeneous_freq=heterogeneous_freq,
        )

    active_pods = [p for p in pods if p.enabled]
    if not active_pods:
        raise ValueError("At least one belt pod must be enabled.")

    # Reference single handheld probe: placed at optimal anterior intercostal window (0 deg),
    # SAME frequency, SAME element count, SAME multi-angle sequence (best-case handheld!).
    handheld_pod = PodSpec(
        pod_id=-1,
        arc_angle_deg=0.0,
        motor_tilt_deg=0.0,
        fc_mhz=fc,
        nelements=nelements,
        pitch_mm=active_pods[0].pitch_mm,
        width_mm=active_pods[0].width_mm,
        bandwidth_pct=active_pods[0].bandwidth_pct,
        attenuation_db_cm_mhz=active_pods[0].attenuation_db_cm_mhz,
        sequence=sequence,
        n_angles=n_angles,
        max_angle_deg=active_pods[0].max_angle_deg,
        diverging_width_deg=active_pods[0].diverging_width_deg,
    )

    rng = np.random.default_rng(seed)
    jitters = [
        (
            (float(rng.normal(0.0, pose_jitter_mm)), float(rng.normal(0.0, pose_jitter_mm)))
            if pose_jitter_mm > 0
            else (0.0, 0.0),
            float(rng.normal(0.0, pose_jitter_mm * 0.4)) if pose_jitter_mm > 0 else 0.0,
        )
        for _ in active_pods
    ]

    # Run handheld + all belt pods in parallel across CPU cores!
    all_jobs: list[tuple[PodSpec, tuple[float, float], float]] = [
        (handheld_pod, (0.0, 0.0), 0.0)
    ] + [(p, j[0], j[1]) for p, j in zip(active_pods, jitters)]

    max_workers = min(len(all_jobs), 8)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                simulate_pod_on_global_grid,
                p,
                phantom,
                x_grid_mm,
                z_grid_mm,
                dynamic_range_db=dynamic_range_db,
                db_threshold_db=db_threshold_db,
                pose_jitter_xy_mm=j_xy,
                pose_jitter_deg=j_deg,
            )
            for p, j_xy, j_deg in all_jobs
        ]
        results = [f.result() for f in futures]

    handheld_res = results[0]
    pod_results = results[1:]

    belt_env, belt_bmode, coverage = fuse_pod_results(
        pod_results, fusion_mode=fusion_mode, dynamic_range_db=dynamic_range_db
    )

    measure_psf = phantom.phantom_id == "isotropic_psf_cyst"
    hh_metrics, hh_seg = evaluate_image_quality(
        handheld_res.envelope,
        handheld_res.bmode,
        x_grid_mm,
        z_grid_mm,
        phantom.target,
        measure_psf=measure_psf,
    )
    belt_metrics, belt_seg = evaluate_image_quality(
        belt_env,
        belt_bmode,
        x_grid_mm,
        z_grid_mm,
        phantom.target,
        measure_psf=measure_psf,
    )

    return BeltComparisonResult(
        phantom=phantom,
        x_grid_mm=x_grid_mm,
        z_grid_mm=z_grid_mm,
        handheld_bmode=handheld_res.bmode,
        handheld_envelope=handheld_res.envelope,
        handheld_pose=handheld_res.pose,
        handheld_metrics=hh_metrics,
        handheld_seg=hh_seg,
        belt_bmode=belt_bmode,
        belt_envelope=belt_env,
        belt_coverage_map=coverage,
        belt_metrics=belt_metrics,
        belt_seg=belt_seg,
        pod_results=pod_results,
        fusion_mode=fusion_mode,
        total_runtime_s=time.perf_counter() - t_start,
    )


def run_micro_motor_auto_aim(
    phantom: AnatomicalPhantom2D,
    *,
    pod_arc_angle_deg: float = -26.0,
    fc_mhz: float = 3.0,
    nelements: int = 32,
    tilt_sweep_deg: list[float] | None = None,
    nx: int = 96,
    nz: int = 96,
) -> dict[str, Any]:
    """Simulate a belt pod's micro-motor sweeping tilt angles to lock onto the target organ.

    Uses a purely acoustic, label-free objective (wall-band acoustic energy & coherence
    inside the doctor's requested dissection ROI) — proving autonomous motor steering
    around rib shadows with real PyMUST RF/IQ physics.
    """
    t0 = time.perf_counter()
    if tilt_sweep_deg is None:
        tilt_sweep_deg = np.linspace(-24.0, 24.0, 9).tolist()

    xmin, xmax, zmin, zmax = phantom.default_grid_bounds_mm
    x_grid_mm, z_grid_mm = np.meshgrid(np.linspace(xmin, xmax, nx), np.linspace(zmin, zmax, nz))

    tgt = phantom.target
    d_in = np.hypot((x_grid_mm - tgt.cx_mm) / tgt.inner_rx_mm, (z_grid_mm - tgt.cz_mm) / tgt.inner_rz_mm)
    d_out = np.hypot((x_grid_mm - tgt.cx_mm) / tgt.outer_rx_mm, (z_grid_mm - tgt.cz_mm) / tgt.outer_rz_mm)
    wall_roi = (d_in >= 0.95) & (d_out <= 1.15)
    lumen_roi = d_in <= 0.7

    def _eval_tilt(tilt_d: float) -> dict[str, Any]:
        pod = PodSpec(
            pod_id=0,
            arc_angle_deg=pod_arc_angle_deg,
            motor_tilt_deg=float(tilt_d),
            fc_mhz=fc_mhz,
            nelements=nelements,
            sequence="diverging",
            n_angles=5,
        )
        res = simulate_pod_on_global_grid(
            pod, phantom, x_grid_mm, z_grid_mm, db_threshold_db=-38.0
        )
        wall_energy = float(np.mean(res.envelope[wall_roi])) if np.any(wall_roi) else 0.0
        lumen_energy = float(np.mean(res.envelope[lumen_roi])) if np.any(lumen_roi) else 1e-9
        roi_coh = float(np.mean(res.coherence[wall_roi])) if np.any(wall_roi) else 0.0
        acoustic_score = float(wall_energy / (lumen_energy + 1e-6) * (0.5 + roi_coh))
        metrics, _ = evaluate_image_quality(res.envelope, res.bmode, x_grid_mm, z_grid_mm, tgt)
        return {
            "motor_tilt_deg": round(float(tilt_d), 2),
            "acoustic_objective": round(acoustic_score, 3),
            "gcnr": round(metrics.gcnr, 3),
            "wall_completeness_pct": round(metrics.wall_completeness_pct, 1),
            "rib_shadow_pct": round(res.rib_shadow_fraction * 100.0, 1),
            "bmode": res.bmode,
        }

    with ThreadPoolExecutor(max_workers=min(len(tilt_sweep_deg), 8)) as pool:
        steps = list(pool.map(_eval_tilt, tilt_sweep_deg))

    best_idx = int(np.argmax([s["acoustic_objective"] for s in steps]))
    best = steps[best_idx]
    baseline = steps[len(steps) // 2]  # 0-deg un-tilted motor position

    return {
        "pod_arc_angle_deg": pod_arc_angle_deg,
        "optimal_motor_tilt_deg": best["motor_tilt_deg"],
        "baseline_tilt_deg": baseline["motor_tilt_deg"],
        "baseline_score": baseline["acoustic_objective"],
        "optimal_score": best["acoustic_objective"],
        "baseline_gcnr": baseline["gcnr"],
        "optimal_gcnr": best["gcnr"],
        "baseline_wall_pct": baseline["wall_completeness_pct"],
        "optimal_wall_pct": best["wall_completeness_pct"],
        "runtime_s": round(time.perf_counter() - t0, 2),
        "sweep": [
            {k: v for k, v in s.items() if k != "bmode"} for s in steps
        ],
        "baseline_bmode": baseline["bmode"],
        "optimal_bmode": best["bmode"],
    }
