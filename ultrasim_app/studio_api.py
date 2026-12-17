from __future__ import annotations

import base64
import io
import math
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import pymust

from ultrasim_app.models import BUILTIN_PROBES
from ultrasim_app.physics.accelerated import SequenceMode, run_multi_angle_2d
from ultrasim_app.physics.belt import (
    FusionMode,
    PodSpec,
    build_default_belt_pods,
    run_handheld_vs_belt_comparison,
    run_micro_motor_auto_aim,
)
from ultrasim_app.physics.matrix3d import (
    MatrixPhantomId,
    MatrixTopology,
    run_matrix3d_simulation,
)
from ultrasim_app.physics.phantoms import (
    MM_TO_M,
    build_phantom_by_id,
)
from ultrasim_app.physics.pymust_compat import (
    build_linear_or_convex_param,
    clone_options,
)


STUDIO_DIST_DIR = Path(__file__).resolve().parent.parent / "studio_ui" / "dist"


def _array_to_png_data_url(
    arr: np.ndarray,
    *,
    cmap_name: str = "gray",
    vmin: float = 0.0,
    vmax: float = 255.0,
) -> str:
    """Encode a 2D scalar array as a crisp lossless base64 PNG data URL."""
    norm = np.clip((np.asarray(arr, dtype=float) - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    if cmap_name == "gray":
        u8 = np.round(norm * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="L")
    else:
        rgba = (matplotlib.colormaps[cmap_name](norm) * 255.0).astype(np.uint8)
        img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# --- Pydantic Request Schemas ---

class PodOverrideRequest(BaseModel):
    pod_id: int
    arc_angle_deg: float
    motor_tilt_deg: float = 0.0
    motor_shift_mm: float = 0.0
    fc_mhz: float = 3.0
    enabled: bool = True


PhantomId = Literal[
    "heart_short_axis",
    "plax_long_axis",
    "a4c_four_chamber",
    "abdominal_aorta_liver",
    "ruq_liver_kidney",
    "isotropic_psf_cyst",
]


class BeltCompareRequest(BaseModel):
    phantom_id: PhantomId = "heart_short_axis"
    enable_ribs: bool = True
    n_pods: int = Field(default=5, ge=1, le=9)
    arc_span_deg: float = Field(default=68.0, ge=0.0, le=160.0)
    fc_mhz: float = Field(default=3.0, ge=1.0, le=10.0)
    nelements: int = Field(default=48, ge=16, le=96)
    sequence: SequenceMode = "diverging"
    n_angles: int = Field(default=7, ge=1, le=15)
    fusion_mode: FusionMode = "weighted_snr"
    pose_jitter_mm: float = Field(default=0.0, ge=0.0, le=3.0)
    heterogeneous_freq: bool = False
    dynamic_range_db: float = Field(default=48.0, ge=20.0, le=80.0)
    grid_size: int = Field(default=150, ge=80, le=220)
    pod_overrides: list[PodOverrideRequest] | None = None


class MotorOptimizeRequest(BaseModel):
    phantom_id: PhantomId = "heart_short_axis"
    enable_ribs: bool = True
    pod_arc_angle_deg: float = Field(default=-26.0, ge=-70.0, le=70.0)
    fc_mhz: float = Field(default=3.0, ge=1.5, le=8.0)


class Matrix3DRequest(BaseModel):
    topology: MatrixTopology = "fermat_spiral"
    phantom_id: MatrixPhantomId = "psf_3d_points"
    fc_mhz: float = Field(default=3.0, ge=1.5, le=8.0)
    nx: int = Field(default=8, ge=4, le=16)
    ny: int = Field(default=8, ge=3, le=16)
    pitch_mm: float = Field(default=0.45, ge=0.20, le=1.2)
    n_sparse_elements: int = Field(default=48, ge=16, le=128)
    aperture_diameter_mm: float = Field(default=7.5, ge=3.0, le=16.0)
    tx_mode: Literal["plane_compound", "diverging", "focused"] = "plane_compound"
    steer_max_deg: float = Field(default=12.0, ge=0.0, le=25.0)
    slice_x_mm: float = Field(default=0.0, ge=-12.0, le=12.0)
    slice_y_mm: float = Field(default=0.0, ge=-12.0, le=12.0)
    slice_z_mm: float = Field(default=32.0, ge=18.0, le=46.0)
    oblique_pitch_deg: float = Field(default=20.0, ge=-45.0, le=45.0)
    oblique_roll_deg: float = Field(default=15.0, ge=-45.0, le=45.0)
    grid_n: int = Field(default=52, ge=32, le=80)
    dynamic_range_db: float = Field(default=45.0, ge=20.0, le=70.0)


class WavefrontMovieRequest(BaseModel):
    builtin_probe: str = "P4-2V"
    fc_mhz: float = Field(default=2.72, ge=1.5, le=8.0)
    nelements: int = Field(default=32, ge=8, le=64)
    tx_mode: Literal["focused", "plane", "diverging"] = "focused"
    focus_x_mm: float = 0.0
    focus_z_mm: float = 38.0
    tilt_deg: float = 12.0
    n_frames: int = Field(default=18, ge=8, le=32)


class SingleProbeExplorerRequest(BaseModel):
    builtin_probe: str = "P4-2V"
    fc_mhz: float = Field(default=3.0, ge=1.5, le=10.0)
    nelements: int = Field(default=48, ge=16, le=128)
    sequence: SequenceMode = "cpwc"
    n_angles: int = Field(default=9, ge=1, le=21)
    max_angle_deg: float = Field(default=15.0, ge=0.0, le=30.0)
    phantom_id: Literal["heart_short_axis", "abdominal_aorta_liver", "isotropic_psf_cyst"] = "isotropic_psf_cyst"
    use_coherence_weighting: bool = False
    dynamic_range_db: float = Field(default=50.0, ge=20.0, le=80.0)


# --- FastAPI App ---

app = FastAPI(
    title="Auri Ultrasound Belt & Piezo Matrix Simulator API",
    version="2.0.0",
    description="Strictly PyMUST-physics-grounded multi-pod ultrasound belt and 3D matrix simulator.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "pymust_version": getattr(pymust, "__version__", "0.1.9"),
        "builtin_probes": BUILTIN_PROBES,
        "studio_ui_built": STUDIO_DIST_DIR.exists(),
    }


@app.get("/api/presets")
def list_presets() -> dict[str, Any]:
    return {
        "belt_presets": [
            {
                "id": "heart_short_axis",
                "code": "PSAX",
                "category": "Cardiac",
                "title": "Parasternal Short-Axis",
                "subtitle": "LV myocardium, papillary muscles & ribs",
                "description": (
                    "Left ventricular short-axis cross-section behind anterior ribs. "
                    "Recovers full 360° myocardial wall and sharp intracavitary papillary muscles."
                ),
                "defaults": {
                    "phantom_id": "heart_short_axis",
                    "enable_ribs": True,
                    "n_pods": 5,
                    "arc_span_deg": 68.0,
                    "fc_mhz": 3.0,
                    "nelements": 48,
                    "sequence": "diverging",
                    "n_angles": 7,
                    "fusion_mode": "weighted_snr",
                },
            },
            {
                "id": "plax_long_axis",
                "code": "PLAX",
                "category": "Cardiac",
                "title": "Parasternal Long-Axis",
                "subtitle": "LV, LA, aortic root, AV & mitral valves",
                "description": (
                    "Longitudinal cardiac plane showing interventricular septum, posterior wall, "
                    "aortic valve cusps, mitral leaflets, and left atrium behind parasternal ribs."
                ),
                "defaults": {
                    "phantom_id": "plax_long_axis",
                    "enable_ribs": True,
                    "n_pods": 5,
                    "arc_span_deg": 72.0,
                    "fc_mhz": 3.0,
                    "nelements": 48,
                    "sequence": "diverging",
                    "n_angles": 7,
                    "fusion_mode": "weighted_snr",
                },
            },
            {
                "id": "a4c_four_chamber",
                "code": "A4C",
                "category": "Cardiac",
                "title": "Apical 4-Chamber",
                "subtitle": "LV, RV, LA, RA & vertical septum",
                "description": (
                    "Classic four-chamber view where vertical interventricular septal dropout "
                    "blinds a single handheld probe; flanking belt pods restore all four chambers."
                ),
                "defaults": {
                    "phantom_id": "a4c_four_chamber",
                    "enable_ribs": True,
                    "n_pods": 5,
                    "arc_span_deg": 76.0,
                    "fc_mhz": 3.0,
                    "nelements": 48,
                    "sequence": "diverging",
                    "n_angles": 7,
                    "fusion_mode": "weighted_snr",
                },
            },
            {
                "id": "abdominal_aorta_liver",
                "code": "AORTA",
                "category": "Abdomen",
                "title": "Abdominal Aorta & Dissection",
                "subtitle": "Intimal flap, liver cyst & bowel gas",
                "description": (
                    "Deep abdominal aorta with steep intimal dissection flap and adjacent liver "
                    "lesions behind a costal rib and bowel-gas shadow."
                ),
                "defaults": {
                    "phantom_id": "abdominal_aorta_liver",
                    "enable_ribs": True,
                    "n_pods": 5,
                    "arc_span_deg": 72.0,
                    "fc_mhz": 3.0,
                    "nelements": 48,
                    "sequence": "diverging",
                    "n_angles": 7,
                    "fusion_mode": "weighted_snr",
                },
            },
            {
                "id": "ruq_liver_kidney",
                "code": "RUQ",
                "category": "Abdomen",
                "title": "Morison's Pouch (Liver/Kidney)",
                "subtitle": "Hepatorenal recess & renal capsule",
                "description": (
                    "Right upper quadrant view of hepatic parenchyma, portal vein, and right "
                    "kidney behind lower 9th/10th costal ribs."
                ),
                "defaults": {
                    "phantom_id": "ruq_liver_kidney",
                    "enable_ribs": True,
                    "n_pods": 5,
                    "arc_span_deg": 72.0,
                    "fc_mhz": 3.2,
                    "nelements": 48,
                    "sequence": "diverging",
                    "n_angles": 7,
                    "fusion_mode": "weighted_snr",
                },
            },
            {
                "id": "isotropic_psf_cyst",
                "code": "PSF",
                "category": "Calibration",
                "title": "Resolution & Cyst Phantom",
                "subtitle": "Wire targets (FWHM) & anechoic cyst",
                "description": (
                    "Quantitative calibration phantom proving isotropic PSF collapse and gCNR gain."
                ),
                "defaults": {
                    "phantom_id": "isotropic_psf_cyst",
                    "enable_ribs": False,
                    "n_pods": 5,
                    "arc_span_deg": 64.0,
                    "fc_mhz": 3.5,
                    "nelements": 48,
                    "sequence": "diverging",
                    "n_angles": 7,
                    "fusion_mode": "weighted_snr",
                },
            },
        ],
        "matrix_topologies": [
            {"id": "fermat_spiral", "name": "Fermat Spiral", "badge": "Sparse"},
            {"id": "dense_grid", "name": "Dense Planar (N×N)", "badge": "Reference"},
            {"id": "multi_row_15d", "name": "1.5D Multi-Row Strip", "badge": "Belt"},
            {"id": "concentric_ring", "name": "Concentric Rings", "badge": "Annular"},
            {"id": "mills_cross", "name": "Mills Cross", "badge": "Orthogonal"},
            {"id": "row_column_rca", "name": "Row-Column (RCA)", "badge": "Low-Ch"},
        ],
        "physics_disclosure": {
            "engine": "PyMUST 0.1.9 (Damien Garcia — MUST, Comput Methods Programs Biomed 2022)",
            "strictly_modeled": [
                "2D & 3D linear Fraunhofer/Fresnel acoustic diffraction (simus / pfield / simus3 / pfield3)",
                "Element width, height, kerf, directivity, and Selfridge/Pesqué baffle obliquity",
                "Frequency-dependent soft-tissue attenuation (dB/cm/MHz) and wideband pulse spectra",
                "Exact sparse delay-and-sum (DAS) IQ migration (dasmtx / dasmtx3) with auto f-number",
                "Exact SE(2)/SE(3) multi-pod belt poses and 6-DOF micro-motor coordinate transforms",
                "Huygens coherent specular interface physics (natural lateral dropout & multi-angle recovery)",
            ],
            "explicit_model_boundaries": [
                "Rib/gas acoustic shadows use an explicit ray-chord bone attenuation mask overlaid on PyMUST's uniform-medium solver.",
                "Constant background sound speed c (1540 m/s): refractive fat/muscle phase aberration is stress-tested via pose jitter rather than full-wave FDTD.",
                "First-order Born linear scattering: tissue harmonics and multiple reverberations are not modeled in PyMUST.",
            ],
        },
    }


@app.post("/api/belt/compare")
def belt_compare(req: BeltCompareRequest) -> dict[str, Any]:
    try:
        phantom = build_phantom_by_id(req.phantom_id, enable_ribs=req.enable_ribs)

        pods: list[PodSpec] | None = None
        if req.pod_overrides:
            pods = [
                PodSpec(
                    pod_id=po.pod_id,
                    arc_angle_deg=po.arc_angle_deg,
                    motor_tilt_deg=po.motor_tilt_deg,
                    motor_shift_mm=po.motor_shift_mm,
                    fc_mhz=po.fc_mhz,
                    nelements=req.nelements,
                    sequence=req.sequence,
                    n_angles=req.n_angles,
                    enabled=po.enabled,
                )
                for po in req.pod_overrides
            ]

        res = run_handheld_vs_belt_comparison(
            phantom,
            pods=pods,
            n_pods=req.n_pods,
            arc_span_deg=req.arc_span_deg,
            fc_mhz=req.fc_mhz,
            nelements=req.nelements,
            sequence=req.sequence,
            n_angles=req.n_angles,
            fusion_mode=req.fusion_mode,
            pose_jitter_mm=req.pose_jitter_mm,
            heterogeneous_freq=req.heterogeneous_freq,
            dynamic_range_db=req.dynamic_range_db,
            nx=req.grid_size,
            nz=req.grid_size,
        )

        # Subsample scatterers cleanly for 3D scene visualization (max ~900 points for smooth 60fps WebGL)
        n_sc = len(phantom.xs_m)
        step = max(n_sc // 900, 1)
        rc_abs = np.abs(phantom.rc[::step])
        rc_norm = rc_abs / max(float(np.max(rc_abs)), 1e-6)

        cov_max = max(float(np.max(res.belt_coverage_map)), 1.0)
        pod_views = [
            {
                "pod_spec": pr.pod_spec.to_dict(),
                "pose": pr.pose.to_dict(),
                "rib_shadow_pct": round(pr.rib_shadow_fraction * 100.0, 1),
                "runtime_s": round(pr.runtime_s, 2),
                "bmode_png": _array_to_png_data_url(pr.bmode, cmap_name="gray", vmin=0, vmax=255),
            }
            for pr in res.pod_results
        ]

        hh_m = res.handheld_metrics.to_dict()
        bl_m = res.belt_metrics.to_dict()

        return {
            "phantom": {
                "id": phantom.phantom_id,
                "name": phantom.name,
                "description": phantom.description,
                "clinical_story": phantom.clinical_story,
                "body_radius_mm": phantom.body_radius_mm,
                "n_scatterers": n_sc,
                "occluders": [o.to_dict() for o in phantom.occluders],
                "target": phantom.target.to_dict(),
                "preview_scatterers": {
                    "x_mm": [round(float(v * 1e3), 2) for v in phantom.xs_m[::step]],
                    "z_mm": [round(float(v * 1e3), 2) for v in phantom.zs_m[::step]],
                    "rc": [round(float(v), 3) for v in rc_norm],
                },
            },
            "grid_bounds_mm": {
                "x_min": float(res.x_grid_mm.min()),
                "x_max": float(res.x_grid_mm.max()),
                "z_min": float(res.z_grid_mm.min()),
                "z_max": float(res.z_grid_mm.max()),
            },
            "handheld": {
                "pose": res.handheld_pose.to_dict(),
                "bmode_png": _array_to_png_data_url(res.handheld_bmode, cmap_name="gray", vmin=0, vmax=255),
                "metrics": hh_m,
                "segmentation": res.handheld_seg.to_dict(),
            },
            "belt": {
                "fusion_mode": res.fusion_mode,
                "bmode_png": _array_to_png_data_url(res.belt_bmode, cmap_name="gray", vmin=0, vmax=255),
                "coverage_png": _array_to_png_data_url(
                    res.belt_coverage_map, cmap_name="inferno", vmin=0.0, vmax=cov_max
                ),
                "metrics": bl_m,
                "segmentation": res.belt_seg.to_dict(),
                "pods": pod_views,
            },
            "deltas": {
                "gcnr_delta": round(bl_m["gcnr"] - hh_m["gcnr"], 3),
                "cnr_delta": round(bl_m["cnr"] - hh_m["cnr"], 2),
                "wall_completeness_delta": round(
                    bl_m["wall_completeness_pct"] - hh_m["wall_completeness_pct"], 1
                ),
                "dice_delta": round(bl_m["dice_score"] - hh_m["dice_score"], 3),
                "speckle_snr_delta": round(bl_m["speckle_snr"] - hh_m["speckle_snr"], 2),
            },
            "total_runtime_s": round(res.total_runtime_s, 2),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/belt/optimize-motor")
def belt_optimize_motor(req: MotorOptimizeRequest) -> dict[str, Any]:
    try:
        phantom = build_phantom_by_id(req.phantom_id, enable_ribs=req.enable_ribs)
        out = run_micro_motor_auto_aim(
            phantom,
            pod_arc_angle_deg=req.pod_arc_angle_deg,
            fc_mhz=req.fc_mhz,
        )
        return {
            "pod_arc_angle_deg": out["pod_arc_angle_deg"],
            "optimal_motor_tilt_deg": out["optimal_motor_tilt_deg"],
            "baseline_tilt_deg": out["baseline_tilt_deg"],
            "baseline_score": out["baseline_score"],
            "optimal_score": out["optimal_score"],
            "baseline_gcnr": out["baseline_gcnr"],
            "optimal_gcnr": out["optimal_gcnr"],
            "baseline_wall_pct": out["baseline_wall_pct"],
            "optimal_wall_pct": out["optimal_wall_pct"],
            "runtime_s": out["runtime_s"],
            "sweep": out["sweep"],
            "baseline_bmode_png": _array_to_png_data_url(out["baseline_bmode"]),
            "optimal_bmode_png": _array_to_png_data_url(out["optimal_bmode"]),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/matrix3d/simulate")
def matrix3d_simulate(req: Matrix3DRequest) -> dict[str, Any]:
    try:
        res = run_matrix3d_simulation(
            topology=req.topology,
            phantom_id=req.phantom_id,
            fc_mhz=req.fc_mhz,
            nx=req.nx,
            ny=req.ny,
            pitch_mm=req.pitch_mm,
            n_sparse_elements=req.n_sparse_elements,
            aperture_diameter_mm=req.aperture_diameter_mm,
            tx_mode=req.tx_mode,
            steer_max_deg=req.steer_max_deg,
            slice_x_mm=req.slice_x_mm,
            slice_y_mm=req.slice_y_mm,
            slice_z_mm=req.slice_z_mm,
            oblique_pitch_deg=req.oblique_pitch_deg,
            oblique_roll_deg=req.oblique_roll_deg,
            grid_n=req.grid_n,
            dynamic_range_db=req.dynamic_range_db,
        )
        return {
            "topology": {
                "id": res.topology.topology,
                "description": res.topology.description,
                "elements_x_mm": [round(float(v), 3) for v in res.topology.elements_xy_mm[0]],
                "elements_y_mm": [round(float(v), 3) for v in res.topology.elements_xy_mm[1]],
                "width_mm": round(res.topology.width_mm, 3),
                "height_mm": round(res.topology.height_mm, 3),
                "aperture_x_mm": round(res.topology.aperture_x_mm, 2),
                "aperture_y_mm": round(res.topology.aperture_y_mm, 2),
                "fill_factor_pct": round(res.topology.fill_factor_pct, 1),
            },
            "hardware_metrics": {
                "n_elements": res.n_elements,
                "fc_mhz": res.fc_mhz,
                "wavelength_mm": round(res.wavelength_mm, 3),
                "pitch_over_lambda": round(res.pitch_over_lambda, 2),
                "grating_lobe_onset_deg": (
                    None
                    if res.grating_lobe_onset_deg is None
                    else round(res.grating_lobe_onset_deg, 1)
                ),
                "est_rf_rate_mb_s": round(res.est_rf_rate_mb_s, 1),
                "fwhm_axial_mm": None if res.fwhm_axial_mm is None else round(res.fwhm_axial_mm, 2),
                "fwhm_lateral_mm": None if res.fwhm_lateral_mm is None else round(res.fwhm_lateral_mm, 2),
                "fwhm_elevational_mm": (
                    None if res.fwhm_elevational_mm is None else round(res.fwhm_elevational_mm, 2)
                ),
                "peak_sidelobe_db": None if res.peak_sidelobe_db is None else round(res.peak_sidelobe_db, 1),
            },
            "slices": {
                "xz_png": _array_to_png_data_url(res.xz_bmode, cmap_name="gray", vmin=0, vmax=255),
                "yz_png": _array_to_png_data_url(res.yz_bmode, cmap_name="gray", vmin=0, vmax=255),
                "xy_png": _array_to_png_data_url(res.xy_bmode, cmap_name="gray", vmin=0, vmax=255),
                "oblique_png": _array_to_png_data_url(res.oblique_bmode, cmap_name="gray", vmin=0, vmax=255),
                "pfield_xz_png": _array_to_png_data_url(res.pfield_xz_db, cmap_name="inferno", vmin=-45, vmax=0),
                "pfield_yz_png": _array_to_png_data_url(res.pfield_yz_db, cmap_name="inferno", vmin=-45, vmax=0),
            },
            "bounds_mm": {
                "x": list(res.x_bounds_mm),
                "y": list(res.y_bounds_mm),
                "z": list(res.z_bounds_mm),
            },
            "slice_positions": {
                "x_mm": res.slice_x_mm,
                "y_mm": res.slice_y_mm,
                "z_mm": res.slice_z_mm,
                "oblique_pitch_deg": res.oblique_pitch_deg,
                "oblique_roll_deg": res.oblique_roll_deg,
            },
            "scatterers_mm": {
                "x": [round(v, 2) for v in res.scatterer_xyz_mm[0]],
                "y": [round(v, 2) for v in res.scatterer_xyz_mm[1]],
                "z": [round(v, 2) for v in res.scatterer_xyz_mm[2]],
            },
            "runtime_s": round(res.runtime_s, 2),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/explorer/simulate")
def explorer_simulate(req: SingleProbeExplorerRequest) -> dict[str, Any]:
    """Single-probe deep physics lab: B-mode, RF/IQ traces, pulse waveform, pressure field, coherence."""
    try:
        t0 = time.perf_counter()
        phantom = build_phantom_by_id(req.phantom_id, enable_ribs=False)
        param = build_linear_or_convex_param(
            builtin_probe=req.builtin_probe,
            fc_mhz=req.fc_mhz,
            nelements=req.nelements,
            pitch_mm=float(pymust.getparam(req.builtin_probe).pitch) / MM_TO_M,
            attenuation_db_cm_mhz=0.45,
            fs_multiplier=4.0,
        )
        xmin, xmax, zmin, zmax = phantom.default_grid_bounds_mm
        xg_m, zg_m = np.meshgrid(
            np.linspace(xmin, xmax, 140) * MM_TO_M,
            np.linspace(zmin, zmax, 140) * MM_TO_M,
        )
        opt = clone_options()
        opt.dBThresh = -45.0

        res = run_multi_angle_2d(
            phantom.xs_m,
            phantom.zs_m,
            phantom.rc,
            xg_m,
            zg_m,
            param,
            sequence=req.sequence,
            n_angles=req.n_angles,
            max_angle_deg=req.max_angle_deg,
            dynamic_range_db=req.dynamic_range_db,
            use_coherence_weighting=req.use_coherence_weighting,
            options=opt,
        )

        # Quick pressure field for center transmit angle
        mid_idx = len(res.tx_delays_list) // 2
        pf, _, _ = pymust.pfield(
            xg_m, None, zg_m, res.tx_delays_list[mid_idx], param, isQuick=True, options=clone_options(opt)
        )
        pf_db = np.clip(20.0 * np.log10(np.maximum(pf / max(float(np.max(pf)), 1e-12), 1e-4)), -45.0, 0.0)

        # Representative center element RF & pulse model
        ch = res.rf_stack.shape[1] // 2
        rf_trace = res.rf_stack[:, ch, mid_idx]
        step_rf = max(len(rf_trace) // 280, 1)
        t_rf_us = (np.arange(len(rf_trace))[::step_rf] / float(param.fs)) * 1e6

        pulse_w, pulse_t = pymust.getpulse(param, 2)

        return {
            "bmode_png": _array_to_png_data_url(res.bmode, cmap_name="gray", vmin=0, vmax=255),
            "pressure_png": _array_to_png_data_url(pf_db, cmap_name="inferno", vmin=-45, vmax=0),
            "coherence_png": _array_to_png_data_url(res.coherence_map, cmap_name="viridis", vmin=0, vmax=1),
            "rf_trace": {
                "t_us": [round(float(v), 2) for v in t_rf_us],
                "amp": [round(float(v), 4) for v in (rf_trace[::step_rf] / max(float(np.max(np.abs(rf_trace))), 1e-12))],
            },
            "pulse": {
                "t_us": [round(float(v * 1e6), 3) for v in pulse_t],
                "amp": [round(float(np.real(v)), 4) for v in pulse_w],
            },
            "angles_deg": [round(a, 1) for a in res.angles_deg],
            "bounds_mm": {"x_min": xmin, "x_max": xmax, "z_min": zmin, "z_max": zmax},
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/explorer/wavefront-movie")
def explorer_wavefront_movie(req: WavefrontMovieRequest) -> dict[str, Any]:
    """Generate genuine PyMUST acoustic wavefront propagation frames via pymust.mkmovie."""
    try:
        t0 = time.perf_counter()
        base = pymust.getparam(req.builtin_probe)
        param = build_linear_or_convex_param(
            builtin_probe=req.builtin_probe,
            fc_mhz=req.fc_mhz,
            nelements=req.nelements,
            pitch_mm=float(base.pitch) / MM_TO_M,
            attenuation_db_cm_mhz=0.3,
            fs_multiplier=4.0,
            tx_cycles=2.0,
        )
        if req.tx_mode == "focused":
            dels = pymust.txdelayFocused(param, req.focus_x_mm * MM_TO_M, req.focus_z_mm * MM_TO_M)
        elif req.tx_mode == "plane":
            dels = pymust.txdelayPlane(param, math.radians(req.tilt_deg))
        else:
            dels = pymust.txdelayCircular(param, math.radians(req.tilt_deg), math.radians(65.0))

        # Include 3 point scatterers so users watch the real wavefront hit & reflect back!
        # param.movie = [width_cm, height_cm, pix_per_cm]
        param.movie = np.array([5.6, 6.4, 15.0], dtype=float)
        opt = clone_options()
        opt.dBThresh = -25.0
        opt.FrequencyStep = 1.4
        opt.ElementSplitting = 1
        xs_m = np.array([-8e-3, 0.0, 10e-3])
        zs_m = np.array([28e-3, 38e-3, 32e-3])
        rc_m = np.array([1.2, 1.5, 1.2])

        frames_3d, info, _ = pymust.mkmovie(xs_m, zs_m, rc_m, dels, param, opt)
        # Sample n_frames evenly across the propagation movie
        total_f = frames_3d.shape[2]
        indices = np.linspace(0, max(total_f - 1, 0), req.n_frames).astype(int)
        vmax = max(float(np.percentile(np.abs(frames_3d), 99.2)), 1e-12)

        frame_urls = []
        frame_times_us = []
        dt_s = float(getattr(info, "TimeStep", 1e-6))
        for idx in indices:
            f2d = frames_3d[:, :, idx]
            frame_urls.append(
                _array_to_png_data_url(f2d, cmap_name="RdBu_r", vmin=-vmax, vmax=vmax)
            )
            frame_times_us.append(round(float(idx * dt_s * 1e6), 2))

        return {
            "frames_png": frame_urls,
            "times_us": frame_times_us,
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Serve built React Studio UI when available
if STUDIO_DIST_DIR.exists():
    assets_dir = STUDIO_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = STUDIO_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(STUDIO_DIST_DIR / "index.html")
