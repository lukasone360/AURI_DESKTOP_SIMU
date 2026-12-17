from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


MM_TO_M = 1e-3


@dataclass
class AcousticOccluder:
    """Physical high-attenuation obstacle (e.g., rib bone or calcified plaque)."""

    label: str
    cx_mm: float
    cz_mm: float
    rx_mm: float
    rz_mm: float
    angle_deg: float = 0.0
    extra_attenuation_db_cm_mhz: float = 14.0  # Cortical bone ~10-20 dB/cm/MHz
    kind: str = "rib"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "cx_mm": self.cx_mm,
            "cz_mm": self.cz_mm,
            "rx_mm": self.rx_mm,
            "rz_mm": self.rz_mm,
            "angle_deg": self.angle_deg,
            "extra_attenuation_db_cm_mhz": self.extra_attenuation_db_cm_mhz,
            "kind": self.kind,
        }


@dataclass
class TargetOrganSpec:
    """Ground-truth target anatomy used for objective segmentation & contrast metrics."""

    label: str
    cx_mm: float
    cz_mm: float
    inner_rx_mm: float
    inner_rz_mm: float
    outer_rx_mm: float
    outer_rz_mm: float
    point_targets_mm: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "cx_mm": self.cx_mm,
            "cz_mm": self.cz_mm,
            "inner_rx_mm": self.inner_rx_mm,
            "inner_rz_mm": self.inner_rz_mm,
            "outer_rx_mm": self.outer_rx_mm,
            "outer_rz_mm": self.outer_rz_mm,
            "point_targets_mm": [list(p) for p in self.point_targets_mm],
        }


@dataclass
class AnatomicalPhantom2D:
    """2D physical scatterer phantom with optional ribs/occluders and ground truth."""

    phantom_id: str
    name: str
    description: str
    clinical_story: str
    body_radius_mm: float
    xs_m: np.ndarray
    zs_m: np.ndarray
    rc: np.ndarray
    occluders: list[AcousticOccluder]
    target: TargetOrganSpec
    default_grid_bounds_mm: tuple[float, float, float, float]  # xmin, xmax, zmin, zmax
    recommended_fc_mhz: float = 3.2
    recommended_belt_arc_deg: float = 68.0
    recommended_pod_count: int = 5
    vx_m_s: np.ndarray | None = None
    vz_m_s: np.ndarray | None = None


def _dense_ellipse_ring(
    cx_mm: float,
    cz_mm: float,
    rx_mm: float,
    rz_mm: float,
    spacing_mm: float,
    amplitude: float,
    rng: np.random.Generator,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * math.pi,
    layers: int = 2,
    layer_step_mm: float = 0.16,
    jitter_mm: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place dense coherent boundary scatterers along a smooth curved anatomical wall.

    By Huygens' principle in PyMUST, scatterers spaced < lambda/2 along a smooth
    curve naturally interfere constructively when perpendicular to a beam and
    destructively when parallel to a beam (producing real specular lateral dropout).
    """
    approx_perim = math.pi * (3.0 * (rx_mm + rz_mm) - math.sqrt((3 * rx_mm + rz_mm) * (rx_mm + 3 * rz_mm)))
    frac = abs(theta_end - theta_start) / (2.0 * math.pi)
    n_pts = max(int(math.ceil(approx_perim * frac / max(spacing_mm, 0.08))), 24)
    xs_list, zs_list, rc_list = [], [], []
    for layer in range(layers):
        offset = (layer - (layers - 1) / 2.0) * layer_step_mm
        thetas = np.linspace(theta_start, theta_end, n_pts, endpoint=False)
        # Pure smooth anatomical interface (zero random phase jitter -> true Huygens specular physics)
        x = cx_mm + (rx_mm + offset) * np.cos(thetas) + (rng.normal(0.0, jitter_mm, n_pts) if jitter_mm > 0 else 0.0)
        z = cz_mm + (rz_mm + offset) * np.sin(thetas) + (rng.normal(0.0, jitter_mm, n_pts) if jitter_mm > 0 else 0.0)
        r = np.full(n_pts, amplitude, dtype=float)
        xs_list.append(x)
        zs_list.append(z)
        rc_list.append(r)
    return (
        np.concatenate(xs_list),
        np.concatenate(zs_list),
        np.concatenate(rc_list),
    )


def _rib_cortex_scatterers(
    occ: AcousticOccluder,
    rng: np.random.Generator,
    spacing_mm: float = 0.25,
    amplitude: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bright anterior cortical reflection of a rib or calcified plaque."""
    # Upper (anterior) arc of the ellipse: theta in [pi, 2*pi] (since z increases downward, sin < 0 is shallower)
    return _dense_ellipse_ring(
        occ.cx_mm,
        occ.cz_mm,
        occ.rx_mm,
        occ.rz_mm,
        spacing_mm=spacing_mm,
        amplitude=amplitude,
        rng=rng,
        theta_start=math.pi * 1.08,
        theta_end=math.pi * 1.92,
        layers=2,
        layer_step_mm=0.22,
        jitter_mm=0.05,
    )


def create_heart_short_axis_phantom(
    seed: int = 7,
    density_scale: float = 1.0,
    enable_ribs: bool = True,
) -> AnatomicalPhantom2D:
    """Hero #1: Cardiac short-axis cross-section behind anterior ribs.

    Anatomy (in mm):
    - Left Ventricle (LV) centered at (0, 62): anechoic blood cavity (r=15mm),
      thick myocardial muscular wall (r=15..24mm), dense coherent endocardial &
      epicardial interfaces (real specular lateral dropout under a single probe!),
      two internal papillary muscles protruding into the LV cavity.
    - Right Ventricle (RV) crescent wrapping anterior-right side of LV.
    - Two anterior ribs at (-20, 20) and (+20, 20) casting real acoustic shadows
      for a central handheld probe while belt pods peek through intercostal windows.
    """
    rng = np.random.default_rng(seed)

    # Background thoracic / pericardial tissue speckle
    n_bg = int(round(2600 * density_scale))
    bx = rng.uniform(-58.0, 58.0, n_bg)
    bz = rng.uniform(12.0, 108.0, n_bg)
    brc = rng.normal(0.0, 0.28, n_bg)

    # LV center & geometry
    lv_x, lv_z = 0.0, 62.0
    r_endo = 15.0
    r_epi = 24.5

    # RV crescent geometry (shifted anterior-left)
    rv_x, rv_z = -17.0, 49.0
    rv_rx, rv_rz = 14.0, 9.5

    # Papillary muscles inside LV cavity
    pap1_x, pap1_z, pap1_r = -6.5, 69.5, 3.8
    pap2_x, pap2_z, pap2_r = 7.5, 68.5, 3.6

    dist_lv = np.hypot(bx - lv_x, bz - lv_z)
    dist_rv = np.hypot((bx - rv_x) / rv_rx, (bz - rv_z) / rv_rz)
    in_lv_cavity = dist_lv < r_endo
    in_myo = (dist_lv >= r_endo) & (dist_lv <= r_epi)
    in_rv_cavity = (dist_rv < 1.0) & (dist_lv > r_epi - 1.5)
    in_pap1 = np.hypot(bx - pap1_x, bz - pap1_z) <= pap1_r
    in_pap2 = np.hypot(bx - pap2_x, bz - pap2_z) <= pap2_r

    # Assign realistic acoustic tissue echogenicity
    # Anechoic blood pools (LV & RV cavities)
    brc[in_lv_cavity] *= 0.04
    brc[in_rv_cavity] *= 0.05
    # Dense myocardium (moderate speckle, bright enough to distinguish from blood)
    brc[in_myo] = rng.normal(0.0, 0.72, int(np.sum(in_myo)))
    # Papillary muscles inside LV
    brc[in_pap1] = rng.normal(0.0, 0.85, int(np.sum(in_pap1)))
    brc[in_pap2] = rng.normal(0.0, 0.85, int(np.sum(in_pap2)))

    # Add extra myocardial tissue scatterers for smooth speckle texture
    n_myo_extra = int(round(900 * density_scale))
    ang_m = rng.uniform(0.0, 2.0 * math.pi, n_myo_extra)
    rad_m = np.sqrt(rng.uniform(r_endo**2, r_epi**2, n_myo_extra))
    mx = lv_x + rad_m * np.cos(ang_m)
    mz = lv_z + rad_m * np.sin(ang_m)
    mrc = rng.normal(0.0, 0.75, n_myo_extra)

    # Coherent specular endocardial, epicardial, and papillary boundaries!
    # Spacing ~0.16 mm (< lambda/3 at 3.0 MHz where lambda = 0.51 mm)
    # -> Genuine Huygens specular reflection: bright perpendicular to beam, drops out laterally!
    endo_x, endo_z, endo_rc = _dense_ellipse_ring(
        lv_x, lv_z, r_endo, r_endo, spacing_mm=0.16, amplitude=1.45, rng=rng, layers=2, jitter_mm=0.0
    )
    epi_x, epi_z, epi_rc = _dense_ellipse_ring(
        lv_x, lv_z, r_epi, r_epi, spacing_mm=0.16, amplitude=1.85, rng=rng, layers=2, jitter_mm=0.0
    )
    p1x, p1z, p1rc = _dense_ellipse_ring(
        pap1_x, pap1_z, pap1_r, pap1_r, spacing_mm=0.18, amplitude=1.15, rng=rng, layers=1, jitter_mm=0.0
    )
    p2x, p2z, p2rc = _dense_ellipse_ring(
        pap2_x, pap2_z, pap2_r, pap2_r, spacing_mm=0.18, amplitude=1.15, rng=rng, layers=1, jitter_mm=0.0
    )

    xs_parts = [bx, mx, endo_x, epi_x, p1x, p2x]
    zs_parts = [bz, mz, endo_z, epi_z, p1z, p2z]
    rc_parts = [brc, mrc, endo_rc, epi_rc, p1rc, p2rc]

    occluders: list[AcousticOccluder] = []
    if enable_ribs:
        # Realistic human parasternal intercostal rib spacing (~13 mm acoustic window)
        occluders = [
            AcousticOccluder(
                label="Left Anterior Rib (3rd Costal)",
                cx_mm=-13.5,
                cz_mm=20.0,
                rx_mm=7.2,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="rib",
            ),
            AcousticOccluder(
                label="Right Anterior Rib / Sternum Edge",
                cx_mm=14.0,
                cz_mm=20.0,
                rx_mm=7.2,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="rib",
            ),
        ]
        # Remove soft tissue scatterers inside bone interior, add bright anterior rib cortex
        for occ in occluders:
            in_bone = ((xs_parts[0] - occ.cx_mm) / occ.rx_mm) ** 2 + (
                (zs_parts[0] - occ.cz_mm) / occ.rz_mm
            ) ** 2 < 0.92
            rc_parts[0][in_bone] *= 0.02
            rx_s, rz_s, rrc_s = _rib_cortex_scatterers(occ, rng)
            xs_parts.append(rx_s)
            zs_parts.append(rz_s)
            rc_parts.append(rrc_s)

    xs_mm = np.concatenate(xs_parts)
    zs_mm = np.concatenate(zs_parts)
    rc_all = np.concatenate(rc_parts)

    # Keep only scatterers inside curved body surface (z > z_skin(x) + 3mm)
    R_body = 150.0
    z_skin = R_body - np.sqrt(np.maximum(R_body**2 - xs_mm**2, 1.0))
    valid = zs_mm > (z_skin + 4.0)

    return AnatomicalPhantom2D(
        phantom_id="heart_short_axis",
        name="Cardiac Short-Axis (Heart behind Ribs)",
        description=(
            "Left & right ventricular chambers with muscular myocardium, coherent "
            "endocardial/epicardial walls, papillary muscles, and anterior rib cage."
        ),
        clinical_story=(
            "Even the best sonographer with a handheld probe loses lateral myocardial walls "
            "to specular dropout and rib shadows, breaking automated chamber segmentation. "
            "Auri's multi-perspective belt peeks through multiple intercostal angles at once "
            "to recover a complete 360° closed myocardial contour in one heartbeat."
        ),
        body_radius_mm=R_body,
        xs_m=xs_mm[valid] * MM_TO_M,
        zs_m=zs_mm[valid] * MM_TO_M,
        rc=rc_all[valid],
        occluders=occluders,
        target=TargetOrganSpec(
            label="Left Ventricle (Endocardium)",
            cx_mm=lv_x,
            cz_mm=lv_z,
            inner_rx_mm=r_endo,
            inner_rz_mm=r_endo,
            outer_rx_mm=r_epi,
            outer_rz_mm=r_epi,
            point_targets_mm=[(pap1_x, pap1_z), (pap2_x, pap2_z)],
        ),
        default_grid_bounds_mm=(-46.0, 46.0, 14.0, 102.0),
        recommended_fc_mhz=3.0,
        recommended_belt_arc_deg=68.0,
        recommended_pod_count=5,
    )


def create_abdominal_aorta_liver_phantom(
    seed: int = 11,
    density_scale: float = 1.0,
    enable_ribs: bool = True,
) -> AnatomicalPhantom2D:
    """Hero #2: Abdominal cross-section with Aorta (dissection flap!), Liver Cyst, Nodule & Ribs."""
    rng = np.random.default_rng(seed)

    n_bg = int(round(2800 * density_scale))
    bx = rng.uniform(-62.0, 62.0, n_bg)
    bz = rng.uniform(12.0, 112.0, n_bg)
    brc = rng.normal(0.0, 0.45, n_bg)

    # Abdominal Aorta with an internal intimal dissection flap!
    ao_x, ao_z, ao_r_in, ao_r_out = 0.0, 68.0, 13.0, 16.5
    # Focal liver cyst (left) & hyperechoic hemangioma/nodule (right)
    cy_x, cy_z, cy_r = -25.0, 54.0, 8.5
    nd_x, nd_z, nd_r = 25.0, 52.0, 6.0

    d_ao = np.hypot(bx - ao_x, bz - ao_z)
    d_cy = np.hypot(bx - cy_x, bz - cy_z)
    d_nd = np.hypot(bx - nd_x, bz - nd_z)

    brc[d_ao < ao_r_in] *= 0.03
    brc[(d_ao >= ao_r_in) & (d_ao <= ao_r_out)] = rng.normal(
        0.0, 0.9, int(np.sum((d_ao >= ao_r_in) & (d_ao <= ao_r_out)))
    )
    brc[d_cy < cy_r] *= 0.03
    brc[d_nd < nd_r] = rng.normal(0.0, 1.35, int(np.sum(d_nd < nd_r)))

    # Smooth specular arterial walls & cyst capsule
    ao_in_x, ao_in_z, ao_in_rc = _dense_ellipse_ring(
        ao_x, ao_z, ao_r_in, ao_r_in, spacing_mm=0.19, amplitude=1.6, rng=rng, layers=2
    )
    ao_out_x, ao_out_z, ao_out_rc = _dense_ellipse_ring(
        ao_x, ao_z, ao_r_out, ao_r_out, spacing_mm=0.19, amplitude=1.8, rng=rng, layers=2
    )
    cy_w_x, cy_w_z, cy_w_rc = _dense_ellipse_ring(
        cy_x, cy_z, cy_r, cy_r, spacing_mm=0.22, amplitude=1.1, rng=rng, layers=1
    )

    # Vertical/steeply-angled intimal dissection flap inside the aorta!
    # A vertical flap is nearly parallel to a 0-deg anterior probe (very weak specular echo),
    # but oblique belt pods strike it nearly perpendicularly -> dramatic flap visibility!
    n_flap = 85
    t_f = np.linspace(-ao_r_in * 0.88, ao_r_in * 0.88, n_flap)
    flap_angle = math.radians(14.0)  # steep, almost vertical
    fx = ao_x + t_f * math.sin(flap_angle) + 0.7 * np.sin(t_f / 4.5)
    fz = ao_z + t_f * math.cos(flap_angle)
    frc = np.full(n_flap, 1.45, dtype=float)

    xs_parts = [bx, ao_in_x, ao_out_x, cy_w_x, fx]
    zs_parts = [bz, ao_in_z, ao_out_z, cy_w_z, fz]
    rc_parts = [brc, ao_in_rc, ao_out_rc, cy_w_rc, frc]

    occluders: list[AcousticOccluder] = []
    if enable_ribs:
        occluders = [
            AcousticOccluder(
                label="Anterior Calcified Plaque / Costal Rib",
                cx_mm=-11.0,
                cz_mm=24.0,
                rx_mm=8.0,
                rz_mm=3.5,
                extra_attenuation_db_cm_mhz=14.0,
                kind="rib",
            ),
            AcousticOccluder(
                label="Bowel Gas Pocket",
                cx_mm=16.0,
                cz_mm=25.0,
                rx_mm=8.5,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="gas",
            ),
        ]
        for occ in occluders:
            in_occ = ((xs_parts[0] - occ.cx_mm) / occ.rx_mm) ** 2 + (
                (zs_parts[0] - occ.cz_mm) / occ.rz_mm
            ) ** 2 < 0.92
            rc_parts[0][in_occ] *= 0.02
            rx_s, rz_s, rrc_s = _rib_cortex_scatterers(occ, rng)
            xs_parts.append(rx_s)
            zs_parts.append(rz_s)
            rc_parts.append(rrc_s)

    xs_mm = np.concatenate(xs_parts)
    zs_mm = np.concatenate(zs_parts)
    rc_all = np.concatenate(rc_parts)

    R_body = 165.0
    z_skin = R_body - np.sqrt(np.maximum(R_body**2 - xs_mm**2, 1.0))
    valid = zs_mm > (z_skin + 4.0)

    return AnatomicalPhantom2D(
        phantom_id="abdominal_aorta_liver",
        name="Abdominal Aorta Dissection & Liver Lesions",
        description=(
            "Deep abdominal aorta containing a steep intimal dissection flap, flanked by a "
            "hypoechoic liver cyst, hyperechoic nodule, costal rib, and bowel-gas pocket."
        ),
        clinical_story=(
            "Steeply oriented aortic dissection flaps and lateral vessel walls sit nearly "
            "parallel to a standard anterior probe while bowel gas shadows the field. "
            "Auri's abdominal belt strikes the flap from oblique flank angles, revealing "
            "the full arterial cross-section, dissection membrane, and flanking lesions."
        ),
        body_radius_mm=R_body,
        xs_m=xs_mm[valid] * MM_TO_M,
        zs_m=zs_mm[valid] * MM_TO_M,
        rc=rc_all[valid],
        occluders=occluders,
        target=TargetOrganSpec(
            label="Abdominal Aorta Lumen",
            cx_mm=ao_x,
            cz_mm=ao_z,
            inner_rx_mm=ao_r_in,
            inner_rz_mm=ao_r_in,
            outer_rx_mm=ao_r_out,
            outer_rz_mm=ao_r_out,
            point_targets_mm=[(cy_x, cy_z), (nd_x, nd_z)],
        ),
        default_grid_bounds_mm=(-48.0, 48.0, 14.0, 104.0),
        recommended_fc_mhz=3.0,
        recommended_belt_arc_deg=72.0,
        recommended_pod_count=5,
    )


def create_isotropic_psf_cyst_phantom(
    seed: int = 19,
    density_scale: float = 1.0,
    enable_ribs: bool = False,
) -> AnatomicalPhantom2D:
    """Hero #3: Quantitative resolution (PSF) + anechoic cyst calibration phantom."""
    rng = np.random.default_rng(seed)

    n_bg = int(round(2200 * density_scale))
    bx = rng.uniform(-50.0, 50.0, n_bg)
    bz = rng.uniform(16.0, 98.0, n_bg)
    brc = rng.normal(0.0, 0.42, n_bg)

    cx, cz, r_in, r_out = 0.0, 62.0, 11.0, 14.5
    d_c = np.hypot(bx - cx, bz - cz)
    brc[d_c < r_in] *= 0.02

    # Crisp wire point targets for exact PSF axial/lateral FWHM measurement
    pts_mm = [
        (0.0, 36.0),
        (-22.0, 62.0),
        (22.0, 62.0),
        (0.0, 86.0),
    ]
    # Clear small window around wire targets so FWHM is unambiguous
    for px, pz in pts_mm:
        near = np.hypot(bx - px, bz - pz) < 4.5
        brc[near] *= 0.05

    px_arr = np.array([p[0] for p in pts_mm], dtype=float)
    pz_arr = np.array([p[1] for p in pts_mm], dtype=float)
    prc_arr = np.full(len(pts_mm), 4.0, dtype=float)

    cw_x, cw_z, cw_rc = _dense_ellipse_ring(
        cx, cz, r_in, r_in, spacing_mm=0.20, amplitude=1.4, rng=rng, layers=2
    )

    xs_mm = np.concatenate([bx, cw_x, px_arr])
    zs_mm = np.concatenate([bz, cw_z, pz_arr])
    rc_all = np.concatenate([brc, cw_rc, prc_arr])

    occluders: list[AcousticOccluder] = []
    if enable_ribs:
        occluders = [
            AcousticOccluder(
                label="Central Acoustic Obstruction",
                cx_mm=0.0,
                cz_mm=22.0,
                rx_mm=9.0,
                rz_mm=3.5,
                extra_attenuation_db_cm_mhz=14.0,
                kind="rib",
            )
        ]

    return AnatomicalPhantom2D(
        phantom_id="isotropic_psf_cyst",
        name="Isotropic PSF & Contrast Calibration Phantom",
        description=(
            "Anechoic circular cyst with specular capsule plus four isolated wire "
            "reflectors for direct axial/lateral FWHM and gCNR benchmarking."
        ),
        clinical_story=(
            "Proves quantitatively how crossing beams from multiple belt perspectives "
            "collapse anisotropic lateral smearing into a sharp, nearly isotropic PSF "
            "while boosting generalized contrast-to-noise ratio (gCNR) and speckle SNR."
        ),
        body_radius_mm=155.0,
        xs_m=xs_mm * MM_TO_M,
        zs_m=zs_mm * MM_TO_M,
        rc=rc_all,
        occluders=occluders,
        target=TargetOrganSpec(
            label="Anechoic Calibration Cyst",
            cx_mm=cx,
            cz_mm=cz,
            inner_rx_mm=r_in,
            inner_rz_mm=r_in,
            outer_rx_mm=r_out,
            outer_rz_mm=r_out,
            point_targets_mm=pts_mm,
        ),
        default_grid_bounds_mm=(-42.0, 42.0, 18.0, 98.0),
        recommended_fc_mhz=3.5,
        recommended_belt_arc_deg=64.0,
        recommended_pod_count=5,
    )


def _dense_line_segment(
    x0_mm: float,
    z0_mm: float,
    x1_mm: float,
    z1_mm: float,
    spacing_mm: float,
    amplitude: float,
    layers: int = 2,
    layer_step_mm: float = 0.16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place coherent boundary scatterers along a smooth anatomical membrane/septum/leaflet."""
    length = math.hypot(x1_mm - x0_mm, z1_mm - z0_mm)
    n_pts = max(int(math.ceil(length / max(spacing_mm, 0.08))), 12)
    tx = (x1_mm - x0_mm) / max(length, 1e-6)
    tz = (z1_mm - z0_mm) / max(length, 1e-6)
    nx, nz = -tz, tx
    t = np.linspace(0.0, 1.0, n_pts)
    xs_l, zs_l, rc_l = [], [], []
    for layer in range(layers):
        off = (layer - (layers - 1) / 2.0) * layer_step_mm
        xs_l.append(x0_mm + t * (x1_mm - x0_mm) + off * nx)
        zs_l.append(z0_mm + t * (z1_mm - z0_mm) + off * nz)
        rc_l.append(np.full(n_pts, amplitude, dtype=float))
    return np.concatenate(xs_l), np.concatenate(zs_l), np.concatenate(rc_l)


def create_plax_long_axis_phantom(
    seed: int = 23,
    density_scale: float = 1.0,
    enable_ribs: bool = True,
) -> AnatomicalPhantom2D:
    """PLAX — Parasternal Long-Axis Cardiac View (Standard Echocardiography Manach).

    Anatomy (in mm):
    - Anterior RV outflow tract (z=35..46)
    - Interventricular septum (IVS) & thick posterior LV wall + pericardium
    - Elongated Left Ventricle (LV) cavity on left (-24..+6, z=54..74)
    - Aortic Root (Ao) with coherent Aortic Valve leaflets exiting right-anterior
    - Left Atrium (LA) posterior to aortic root (+8..+28, z=61..76)
    - Anterior & Posterior Mitral Valve (MV) leaflets opening into the LV
    - Parasternal anterior ribs shadowing the LV apex and aortic root
    """
    rng = np.random.default_rng(seed)

    n_bg = int(round(2700 * density_scale))
    bx = rng.uniform(-58.0, 58.0, n_bg)
    bz = rng.uniform(14.0, 108.0, n_bg)
    brc = rng.normal(0.0, 0.28, n_bg)

    # Elongated LV cavity (slightly tilted upward toward aortic root)
    lv_cx, lv_cz, lv_rx, lv_rz = -9.0, 62.0, 19.5, 11.5
    ang_lv = math.radians(-10.0)
    cl, sl = math.cos(ang_lv), math.sin(ang_lv)
    dx_lv = (bx - lv_cx) * cl + (bz - lv_cz) * sl
    dz_lv = -(bx - lv_cx) * sl + (bz - lv_cz) * cl
    d_lv_in = np.hypot(dx_lv / lv_rx, dz_lv / lv_rz)
    d_lv_out = np.hypot(dx_lv / (lv_rx + 7.5), dz_lv / (lv_rz + 7.5))

    # Left Atrium (LA) posterior-right of LV
    la_cx, la_cz, la_rx, la_rz = 19.5, 67.5, 11.5, 9.0
    d_la = np.hypot((bx - la_cx) / la_rx, (bz - la_cz) / la_rz)

    # Aortic Root (Ao) anterior-right of LV
    ao_cx, ao_cz, ao_rx, ao_rz = 20.5, 49.0, 14.0, 6.2
    ang_ao = math.radians(-14.0)
    ca, sa = math.cos(ang_ao), math.sin(ang_ao)
    dx_ao = (bx - ao_cx) * ca + (bz - ao_cz) * sa
    dz_ao = -(bx - ao_cx) * sa + (bz - ao_cz) * ca
    d_ao = np.hypot(dx_ao / ao_rx, dz_ao / ao_rz)

    # Right Ventricle (RV) outflow tract anterior to septum
    rv_cx, rv_cz, rv_rx, rv_rz = -5.0, 39.5, 22.0, 6.5
    d_rv = np.hypot((bx - rv_cx) / rv_rx, (bz - rv_cz) / rv_rz)

    # Assign chamber blood pools & muscular myocardium
    in_blood = (d_lv_in < 1.0) | (d_la < 1.0) | (d_ao < 1.0) | (d_rv < 1.0)
    in_myo = (d_lv_out <= 1.0) & (~in_blood)
    brc[in_myo] = rng.normal(0.0, 0.72, int(np.sum(in_myo)))
    brc[in_blood] *= 0.03

    # Coherent endocardial & epicardial walls of LV
    def _rot_ellipse(cx: float, cz: float, rx: float, rz: float, ang_rad: float, amp: float, layers: int = 2):
        ex, ez, erc = _dense_ellipse_ring(0.0, 0.0, rx, rz, spacing_mm=0.18, amplitude=amp, rng=rng, layers=layers, jitter_mm=0.0)
        c0, s0 = math.cos(ang_rad), math.sin(ang_rad)
        return cx + ex * c0 - ez * s0, cz + ex * s0 + ez * c0, erc

    lv_ix, lv_iz, lv_irc = _rot_ellipse(lv_cx, lv_cz, lv_rx, lv_rz, ang_lv, 1.45, layers=2)
    # Open the mitral/aortic outflow junction on the right side of the LV ring
    keep_lv = ~((lv_ix > 5.0) & (lv_iz > 48.0) & (lv_iz < 71.0))
    lv_ox, lv_oz, lv_orc = _rot_ellipse(lv_cx, lv_cz, lv_rx + 7.5, lv_rz + 7.5, ang_lv, 1.75, layers=2)
    la_x, la_z, la_rc = _dense_ellipse_ring(la_cx, la_cz, la_rx, la_rz, spacing_mm=0.20, amplitude=1.35, rng=rng, layers=2, jitter_mm=0.0)
    keep_la = ~((la_x < 10.5) & (la_z > 59.0) & (la_z < 73.0))

    # Aortic root anterior & posterior walls + Aortic Valve cusps
    ao_top_x, ao_top_z, ao_top_rc = _dense_line_segment(6.0, 46.5, 34.0, 40.5, 0.17, 1.65, layers=2)
    ao_bot_x, ao_bot_z, ao_bot_rc = _dense_line_segment(8.0, 58.0, 35.0, 52.0, 0.17, 1.65, layers=2)
    av1_x, av1_z, av1_rc = _dense_line_segment(15.5, 45.0, 21.5, 50.0, 0.16, 1.55, layers=1)
    av2_x, av2_z, av2_rc = _dense_line_segment(16.5, 55.5, 21.5, 50.0, 0.16, 1.55, layers=1)

    # Anterior & posterior Mitral Valve leaflets opening into LV cavity
    mv1_x, mv1_z, mv1_rc = _dense_line_segment(8.5, 58.0, -3.5, 62.5, 0.16, 1.55, layers=1)
    mv2_x, mv2_z, mv2_rc = _dense_line_segment(9.5, 72.0, 1.0, 67.5, 0.16, 1.45, layers=1)

    # Anterior RV wall
    rv_x, rv_z, rv_rc = _dense_line_segment(-26.0, 34.5, 16.0, 32.5, 0.20, 1.40, layers=2)

    xs_parts = [bx, lv_ix[keep_lv], lv_ox, la_x[keep_la], ao_top_x, ao_bot_x, av1_x, av2_x, mv1_x, mv2_x, rv_x]
    zs_parts = [bz, lv_iz[keep_lv], lv_oz, la_z[keep_la], ao_top_z, ao_bot_z, av1_z, av2_z, mv1_z, mv2_z, rv_z]
    rc_parts = [brc, lv_irc[keep_lv], lv_orc, la_rc[keep_la], ao_top_rc, ao_bot_rc, av1_rc, av2_rc, mv1_rc, mv2_rc, rv_rc]

    occluders: list[AcousticOccluder] = []
    if enable_ribs:
        occluders = [
            AcousticOccluder(
                label="Left Parasternal Rib (3rd)",
                cx_mm=-15.5,
                cz_mm=20.0,
                rx_mm=7.5,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="rib",
            ),
            AcousticOccluder(
                label="Right Sternal Border / Rib (4th)",
                cx_mm=14.5,
                cz_mm=20.0,
                rx_mm=7.5,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="rib",
            ),
        ]
        for occ in occluders:
            in_bone = ((xs_parts[0] - occ.cx_mm) / occ.rx_mm) ** 2 + ((zs_parts[0] - occ.cz_mm) / occ.rz_mm) ** 2 < 0.92
            rc_parts[0][in_bone] *= 0.02
            rx_s, rz_s, rrc_s = _rib_cortex_scatterers(occ, rng)
            xs_parts.append(rx_s)
            zs_parts.append(rz_s)
            rc_parts.append(rrc_s)

    xs_mm = np.concatenate(xs_parts)
    zs_mm = np.concatenate(zs_parts)
    rc_all = np.concatenate(rc_parts)
    R_body = 150.0
    z_skin = R_body - np.sqrt(np.maximum(R_body**2 - xs_mm**2, 1.0))
    valid = zs_mm > (z_skin + 4.0)

    return AnatomicalPhantom2D(
        phantom_id="plax_long_axis",
        name="PLAX — Parasternal Long-Axis",
        description="Longitudinal LV, RV outflow, interventricular septum, aortic root/valve, mitral leaflets, and left atrium behind ribs.",
        clinical_story=(
            "In PLAX, anterior ribs shadow the apical LV and aortic root while steep valve leaflets "
            "drop out on a single probe. Multi-angle belt compounding restores the full long-axis "
            "LV cavity, aortic valve cusps, and mitral apparatus simultaneously."
        ),
        body_radius_mm=R_body,
        xs_m=xs_mm[valid] * MM_TO_M,
        zs_m=zs_mm[valid] * MM_TO_M,
        rc=rc_all[valid],
        occluders=occluders,
        target=TargetOrganSpec(
            label="LV Long-Axis Cavity",
            cx_mm=lv_cx,
            cz_mm=lv_cz,
            inner_rx_mm=lv_rx,
            inner_rz_mm=lv_rz,
            outer_rx_mm=lv_rx + 7.5,
            outer_rz_mm=lv_rz + 7.5,
        ),
        default_grid_bounds_mm=(-46.0, 46.0, 14.0, 102.0),
        recommended_fc_mhz=3.0,
        recommended_belt_arc_deg=72.0,
        recommended_pod_count=5,
    )


def create_a4c_four_chamber_phantom(
    seed: int = 31,
    density_scale: float = 1.0,
    enable_ribs: bool = True,
) -> AnatomicalPhantom2D:
    """A4C — Apical 4-Chamber Cardiac View (Classic Vertical Septal Dropout Proof!).

    In standard hospital A4C echocardiography, the interventricular septum (IVS) and
    interatrial septum (IAS) run VERTICALLY — parallel to a handheld probe's beam — causing
    notorious specular septal dropout. Auri's flanking pods strike the septum obliquely and
    recover all 4 chambers (LV, RV, LA, RA) and vertical septa completely.
    """
    rng = np.random.default_rng(seed)

    n_bg = int(round(2700 * density_scale))
    bx = rng.uniform(-58.0, 58.0, n_bg)
    bz = rng.uniform(14.0, 108.0, n_bg)
    brc = rng.normal(0.0, 0.25, n_bg)

    # Outer cardiac silhouette (apex at top z=32, base at bottom z=90)
    h_cx, h_cz, h_rx, h_rz = 0.0, 62.0, 29.0, 30.0
    d_heart_out = np.hypot((bx - h_cx) / h_rx, (bz - h_cz) / h_rz)

    # Four chambers (echo convention: LV on right, RV on left; ventricles top, atria bottom)
    lv_cx, lv_cz, lv_rx, lv_rz = 11.0, 52.5, 9.5, 15.0
    rv_cx, rv_cz, rv_rx, rv_rz = -11.5, 53.5, 8.8, 13.5
    la_cx, la_cz, la_rx, la_rz = 10.5, 76.5, 9.2, 8.8
    ra_cx, ra_cz, ra_rx, ra_rz = -10.5, 76.5, 8.8, 8.5

    in_lv = np.hypot((bx - lv_cx) / lv_rx, (bz - lv_cz) / lv_rz) < 1.0
    in_rv = np.hypot((bx - rv_cx) / rv_rx, (bz - rv_cz) / rv_rz) < 1.0
    in_la = np.hypot((bx - la_cx) / la_rx, (bz - la_cz) / la_rz) < 1.0
    in_ra = np.hypot((bx - ra_cx) / ra_rx, (bz - ra_cz) / ra_rz) < 1.0
    in_blood = in_lv | in_rv | in_la | in_ra
    in_myo = (d_heart_out <= 1.0) & (~in_blood)

    brc[in_myo] = rng.normal(0.0, 0.70, int(np.sum(in_myo)))
    brc[in_blood] *= 0.03

    # Coherent outer pericardium & chamber endocardial borders
    per_x, per_z, per_rc = _dense_ellipse_ring(h_cx, h_cz, h_rx, h_rz, 0.18, 1.75, rng=rng, layers=2, jitter_mm=0.0)
    lv_x, lv_z, lv_rc = _dense_ellipse_ring(lv_cx, lv_cz, lv_rx, lv_rz, 0.16, 1.45, rng=rng, layers=2, jitter_mm=0.0)
    rv_x, rv_z, rv_rc = _dense_ellipse_ring(rv_cx, rv_cz, rv_rx, rv_rz, 0.16, 1.35, rng=rng, layers=2, jitter_mm=0.0)
    la_x, la_z, la_rc = _dense_ellipse_ring(la_cx, la_cz, la_rx, la_rz, 0.18, 1.35, rng=rng, layers=2, jitter_mm=0.0)
    ra_x, ra_z, ra_rc = _dense_ellipse_ring(ra_cx, ra_cz, ra_rx, ra_rz, 0.18, 1.30, rng=rng, layers=2, jitter_mm=0.0)

    # Vertical Interventricular Septum (IVS) & Interatrial Septum (IAS) — parallel to 0-deg beam!
    ivs_x, ivs_z, ivs_rc = _dense_line_segment(-0.5, 36.5, 0.0, 68.5, 0.15, 1.75, layers=2, layer_step_mm=0.25)
    ias_x, ias_z, ias_rc = _dense_line_segment(0.0, 68.5, 0.0, 86.0, 0.15, 1.55, layers=2, layer_step_mm=0.20)

    # Mitral & Tricuspid horizontal AV valve planes
    mv_x, mv_z, mv_rc = _dense_line_segment(2.5, 67.5, 19.5, 67.0, 0.16, 1.50, layers=1)
    tv_x, tv_z, tv_rc = _dense_line_segment(-19.5, 68.0, -2.5, 67.5, 0.16, 1.45, layers=1)

    xs_parts = [bx, per_x, lv_x, rv_x, la_x, ra_x, ivs_x, ias_x, mv_x, tv_x]
    zs_parts = [bz, per_z, lv_z, rv_z, la_z, ra_z, ivs_z, ias_z, mv_z, tv_z]
    rc_parts = [brc, per_rc, lv_rc, rv_rc, la_rc, ra_rc, ivs_rc, ias_rc, mv_rc, tv_rc]

    occluders: list[AcousticOccluder] = []
    if enable_ribs:
        occluders = [
            AcousticOccluder(
                label="Left Lung Edge / 5th Rib",
                cx_mm=-16.0,
                cz_mm=21.0,
                rx_mm=7.8,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="rib",
            ),
            AcousticOccluder(
                label="Apical Costal Rib (6th)",
                cx_mm=16.5,
                cz_mm=21.0,
                rx_mm=7.8,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=16.0,
                kind="rib",
            ),
        ]
        for occ in occluders:
            in_bone = ((xs_parts[0] - occ.cx_mm) / occ.rx_mm) ** 2 + ((zs_parts[0] - occ.cz_mm) / occ.rz_mm) ** 2 < 0.92
            rc_parts[0][in_bone] *= 0.02
            rx_s, rz_s, rrc_s = _rib_cortex_scatterers(occ, rng)
            xs_parts.append(rx_s)
            zs_parts.append(rz_s)
            rc_parts.append(rrc_s)

    xs_mm = np.concatenate(xs_parts)
    zs_mm = np.concatenate(zs_parts)
    rc_all = np.concatenate(rc_parts)
    R_body = 150.0
    z_skin = R_body - np.sqrt(np.maximum(R_body**2 - xs_mm**2, 1.0))
    valid = zs_mm > (z_skin + 4.0)

    return AnatomicalPhantom2D(
        phantom_id="a4c_four_chamber",
        name="A4C — Apical 4-Chamber",
        description="Four-chamber cardiac view (LV, RV, LA, RA) with vertical interventricular/interatrial septa and AV valves.",
        clinical_story=(
            "In Apical 4-Chamber views, the vertical interventricular septum runs parallel to a "
            "handheld beam, causing classic septal dropout and broken LV/RV segmentation. "
            "Flanking belt pods strike the vertical septum obliquely, cleanly delineating all four chambers."
        ),
        body_radius_mm=R_body,
        xs_m=xs_mm[valid] * MM_TO_M,
        zs_m=zs_mm[valid] * MM_TO_M,
        rc=rc_all[valid],
        occluders=occluders,
        target=TargetOrganSpec(
            label="Left Ventricle (A4C)",
            cx_mm=lv_cx,
            cz_mm=lv_cz,
            inner_rx_mm=lv_rx,
            inner_rz_mm=lv_rz,
            outer_rx_mm=lv_rx + 5.5,
            outer_rz_mm=lv_rz + 5.5,
        ),
        default_grid_bounds_mm=(-46.0, 46.0, 14.0, 102.0),
        recommended_fc_mhz=3.0,
        recommended_belt_arc_deg=76.0,
        recommended_pod_count=5,
    )


def create_ruq_liver_kidney_phantom(
    seed: int = 37,
    density_scale: float = 1.0,
    enable_ribs: bool = True,
) -> AnatomicalPhantom2D:
    """RUQ — Right Upper Quadrant / Morison's Pouch (Liver + Right Kidney behind Lower Ribs)."""
    rng = np.random.default_rng(seed)

    n_bg = int(round(2800 * density_scale))
    bx = rng.uniform(-60.0, 60.0, n_bg)
    bz = rng.uniform(14.0, 110.0, n_bg)
    brc = rng.normal(0.0, 0.45, n_bg)

    # Right Kidney longitudinal bean-shaped cross-section
    k_cx, k_cz, k_rx, k_rz = 4.0, 64.0, 22.0, 12.5
    ang_k = math.radians(8.0)
    ck, sk = math.cos(ang_k), math.sin(ang_k)
    dx_k = (bx - k_cx) * ck + (bz - k_cz) * sk
    dz_k = -(bx - k_cx) * sk + (bz - k_cz) * ck
    d_k_cap = np.hypot(dx_k / k_rx, dz_k / k_rz)
    d_k_sinus = np.hypot(dx_k / (k_rx * 0.48), dz_k / (k_rz * 0.42))

    # Renal cortex is hypoechoic relative to liver; central renal sinus fat is bright echogenic
    in_cortex = (d_k_cap < 1.0) & (d_k_sinus >= 1.0)
    in_sinus = d_k_sinus < 1.0
    brc[in_cortex] = rng.normal(0.0, 0.14, int(np.sum(in_cortex)))
    brc[in_sinus] = rng.normal(0.0, 1.15, int(np.sum(in_sinus)))

    # Adjacent portal vein branch & small hepatic cyst in liver anteriorly-left
    pv_cx, pv_cz, pv_r = -22.0, 48.0, 5.5
    brc[np.hypot(bx - pv_cx, bz - pv_cz) < pv_r] *= 0.03

    # Coherent bright renal capsule (Gerota's fascia / Morison's pouch interface) & sinus border
    ex, ez, erc = _dense_ellipse_ring(0.0, 0.0, k_rx, k_rz, 0.18, 1.75, rng=rng, layers=2, jitter_mm=0.0)
    k_cap_x = k_cx + ex * ck - ez * sk
    k_cap_z = k_cz + ex * sk + ez * ck

    sx, sz, src = _dense_ellipse_ring(0.0, 0.0, k_rx * 0.48, k_rz * 0.42, 0.22, 1.25, rng=rng, layers=1, jitter_mm=0.0)
    k_sin_x = k_cx + sx * ck - sz * sk
    k_sin_z = k_cz + sx * sk + sz * ck

    pv_x, pv_z, pv_rc = _dense_ellipse_ring(pv_cx, pv_cz, pv_r, pv_r, 0.20, 1.45, rng=rng, layers=2, jitter_mm=0.0)

    xs_parts = [bx, k_cap_x, k_sin_x, pv_x]
    zs_parts = [bz, k_cap_z, k_sin_z, pv_z]
    rc_parts = [brc, erc, src, pv_rc]

    occluders: list[AcousticOccluder] = []
    if enable_ribs:
        occluders = [
            AcousticOccluder(
                label="9th Costal Rib",
                cx_mm=-13.0,
                cz_mm=21.0,
                rx_mm=7.5,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=15.0,
                kind="rib",
            ),
            AcousticOccluder(
                label="10th Costal Rib",
                cx_mm=16.5,
                cz_mm=21.0,
                rx_mm=7.5,
                rz_mm=3.8,
                extra_attenuation_db_cm_mhz=15.0,
                kind="rib",
            ),
        ]
        for occ in occluders:
            in_bone = ((xs_parts[0] - occ.cx_mm) / occ.rx_mm) ** 2 + ((zs_parts[0] - occ.cz_mm) / occ.rz_mm) ** 2 < 0.92
            rc_parts[0][in_bone] *= 0.02
            rx_s, rz_s, rrc_s = _rib_cortex_scatterers(occ, rng)
            xs_parts.append(rx_s)
            zs_parts.append(rz_s)
            rc_parts.append(rrc_s)

    xs_mm = np.concatenate(xs_parts)
    zs_mm = np.concatenate(zs_parts)
    rc_all = np.concatenate(rc_parts)
    R_body = 165.0
    z_skin = R_body - np.sqrt(np.maximum(R_body**2 - xs_mm**2, 1.0))
    valid = zs_mm > (z_skin + 4.0)

    return AnatomicalPhantom2D(
        phantom_id="ruq_liver_kidney",
        name="RUQ — Morison's Pouch (Liver & Kidney)",
        description="Right upper quadrant abdominal view showing hepatic parenchyma, portal vein, and right kidney cortex/sinus behind lower ribs.",
        clinical_story=(
            "Lower costal ribs routinely shadow the upper pole of the kidney and hepatorenal recess "
            "(Morison's pouch), forcing sonographers to ask patients to hold deep breaths. "
            "Auri's abdominal belt peeks between ribs to capture the full renal capsule and liver continuously."
        ),
        body_radius_mm=R_body,
        xs_m=xs_mm[valid] * MM_TO_M,
        zs_m=zs_mm[valid] * MM_TO_M,
        rc=rc_all[valid],
        occluders=occluders,
        target=TargetOrganSpec(
            label="Right Kidney Capsule",
            cx_mm=k_cx,
            cz_mm=k_cz,
            inner_rx_mm=k_rx * 0.92,
            inner_rz_mm=k_rz * 0.92,
            outer_rx_mm=k_rx * 1.15,
            outer_rz_mm=k_rz * 1.15,
        ),
        default_grid_bounds_mm=(-48.0, 48.0, 14.0, 104.0),
        recommended_fc_mhz=3.2,
        recommended_belt_arc_deg=72.0,
        recommended_pod_count=5,
    )


def build_phantom_by_id(
    phantom_id: str,
    *,
    seed: int = 7,
    density_scale: float = 1.0,
    enable_ribs: bool = True,
) -> AnatomicalPhantom2D:
    pid = phantom_id.lower().strip()
    if pid == "heart_short_axis":
        return create_heart_short_axis_phantom(
            seed=seed, density_scale=density_scale, enable_ribs=enable_ribs
        )
    if pid == "plax_long_axis":
        return create_plax_long_axis_phantom(
            seed=seed, density_scale=density_scale, enable_ribs=enable_ribs
        )
    if pid == "a4c_four_chamber":
        return create_a4c_four_chamber_phantom(
            seed=seed, density_scale=density_scale, enable_ribs=enable_ribs
        )
    if pid == "abdominal_aorta_liver":
        return create_abdominal_aorta_liver_phantom(
            seed=seed, density_scale=density_scale, enable_ribs=enable_ribs
        )
    if pid == "ruq_liver_kidney":
        return create_ruq_liver_kidney_phantom(
            seed=seed, density_scale=density_scale, enable_ribs=enable_ribs
        )
    if pid == "isotropic_psf_cyst":
        return create_isotropic_psf_cyst_phantom(
            seed=seed, density_scale=density_scale, enable_ribs=enable_ribs
        )
    raise ValueError(f"Unknown phantom_id: {phantom_id}")


def ray_ellipse_chord_length_m(
    p0_x: float,
    p0_z: float,
    x_pts: np.ndarray,
    z_pts: np.ndarray,
    occ: AcousticOccluder,
) -> np.ndarray:
    """Exact analytical chord length (in m) of ray segment p0 -> pts intersecting an ellipse."""
    cx = occ.cx_mm * MM_TO_M
    cz = occ.cz_mm * MM_TO_M
    rx = max(occ.rx_mm * MM_TO_M, 1e-6)
    rz = max(occ.rz_mm * MM_TO_M, 1e-6)

    # Shift to ellipse center (supporting optional rotation angle)
    ang = math.radians(occ.angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    ox0 = p0_x - cx
    oz0 = p0_z - cz
    dx0 = x_pts - p0_x
    dz0 = z_pts - p0_z

    # Rotate into ellipse frame and scale to unit circle
    ox = (ox0 * ca + oz0 * sa) / rx
    oz = (-ox0 * sa + oz0 * ca) / rz
    dx = (dx0 * ca + dz0 * sa) / rx
    dz = (-dx0 * sa + dz0 * ca) / rz

    A = dx * dx + dz * dz
    B = 2.0 * (ox * dx + oz * dz)
    C = ox * ox + oz * oz - 1.0

    disc = B * B - 4.0 * A * C
    hit = (disc > 0.0) & (A > 1e-18)
    chord = np.zeros_like(x_pts, dtype=float)
    if not np.any(hit):
        return chord

    sqrt_d = np.sqrt(disc[hit])
    a_h = A[hit]
    b_h = B[hit]
    t1 = (-b_h - sqrt_d) / (2.0 * a_h)
    t2 = (-b_h + sqrt_d) / (2.0 * a_h)

    # Clamp intersection interval to segment [0, 1]
    t_enter = np.clip(np.minimum(t1, t2), 0.0, 1.0)
    t_exit = np.clip(np.maximum(t1, t2), 0.0, 1.0)
    dt = np.maximum(t_exit - t_enter, 0.0)
    seg_len = np.hypot(dx0[hit], dz0[hit])
    chord[hit] = dt * seg_len
    return chord
