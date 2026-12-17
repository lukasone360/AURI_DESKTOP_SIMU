from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from ultrasim_app.physics.phantoms import TargetOrganSpec


@dataclass
class SegmentationResult:
    """Automated 360-degree organ wall segmentation result from B-mode envelope."""

    angles_deg: list[float]
    detected_x_mm: list[float | None]
    detected_z_mm: list[float | None]
    gt_x_mm: list[float]
    gt_z_mm: list[float]
    wall_detected_flags: list[bool]
    wall_completeness_pct: float
    dice_score: float
    mean_boundary_error_mm: float
    segmented_area_cm2: float
    gt_area_cm2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "angles_deg": self.angles_deg,
            "detected_x_mm": self.detected_x_mm,
            "detected_z_mm": self.detected_z_mm,
            "gt_x_mm": self.gt_x_mm,
            "gt_z_mm": self.gt_z_mm,
            "wall_detected_flags": self.wall_detected_flags,
            "wall_completeness_pct": round(self.wall_completeness_pct, 1),
            "dice_score": round(self.dice_score, 3),
            "mean_boundary_error_mm": round(self.mean_boundary_error_mm, 2),
            "segmented_area_cm2": round(self.segmented_area_cm2, 2),
            "gt_area_cm2": round(self.gt_area_cm2, 2),
        }


@dataclass
class ImageQualityMetrics:
    """Objective ultrasound physics quality scorecard (no cosmetic tuning)."""

    contrast_ratio_db: float
    cnr: float
    gcnr: float
    speckle_snr: float
    wall_completeness_pct: float
    dice_score: float
    mean_boundary_error_mm: float
    psf_axial_fwhm_mm: float | None = None
    psf_lateral_fwhm_mm: float | None = None
    psf_isotropy_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "contrast_ratio_db": round(self.contrast_ratio_db, 2),
            "cnr": round(self.cnr, 2),
            "gcnr": round(self.gcnr, 3),
            "speckle_snr": round(self.speckle_snr, 2),
            "wall_completeness_pct": round(self.wall_completeness_pct, 1),
            "dice_score": round(self.dice_score, 3),
            "mean_boundary_error_mm": round(self.mean_boundary_error_mm, 2),
            "psf_axial_fwhm_mm": (
                None if self.psf_axial_fwhm_mm is None else round(self.psf_axial_fwhm_mm, 2)
            ),
            "psf_lateral_fwhm_mm": (
                None if self.psf_lateral_fwhm_mm is None else round(self.psf_lateral_fwhm_mm, 2)
            ),
            "psf_isotropy_ratio": (
                None if self.psf_isotropy_ratio is None else round(self.psf_isotropy_ratio, 2)
            ),
        }


def compute_gcnr(region_a: np.ndarray, region_b: np.ndarray, n_bins: int = 80) -> float:
    """Generalized Contrast-to-Noise Ratio (Rodriguez-Molares et al., IEEE TUFFC 2020).

    Invariant to monotonic dynamic-range transformations: gCNR in [0, 1].
    """
    a = region_a[np.isfinite(region_a)]
    b = region_b[np.isfinite(region_b)]
    if a.size < 8 or b.size < 8:
        return 0.0
    lo = float(min(np.min(a), np.min(b)))
    hi = float(max(np.max(a), np.max(b)))
    if hi <= lo + 1e-12:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=False)
    hb, _ = np.histogram(b, bins=edges, density=False)
    pa = ha / max(float(np.sum(ha)), 1.0)
    pb = hb / max(float(np.sum(hb)), 1.0)
    ovl = float(np.sum(np.minimum(pa, pb)))
    return float(np.clip(1.0 - ovl, 0.0, 1.0))


def segment_target_organ_360(
    bmode: np.ndarray,
    x_grid_mm: np.ndarray,
    z_grid_mm: np.ndarray,
    target: TargetOrganSpec,
    n_spokes: int = 72,
    wall_contrast_threshold_bmode: float = 42.0,
) -> SegmentationResult:
    """Automated polar-spoke 360-degree endocardial/wall contour detector.

    Runs the EXACT same unbiased algorithm on both single-probe and belt images:
    - Samples 72 radial spokes from the chamber center.
    - For each spoke, checks if a physical wall ridge exists above the dark lumen floor
      by at least `wall_contrast_threshold_bmode` grayscale levels (~8-10 dB).
    - Where the wall is present, locates the inner lumen-to-wall rising edge.
    - Where lateral dropout or rib shadowing erases the wall, marks the spoke as missed,
      yielding an objective 360° Wall Completeness (%) and Dice score.
    """
    # Gentle isotropic smoothing to avoid single-speckle false triggers
    img = ndimage.gaussian_filter(bmode.astype(float), sigma=1.1)

    x_axis = x_grid_mm[0, :]
    z_axis = z_grid_mm[:, 0]
    dx = float(x_axis[1] - x_axis[0]) if len(x_axis) > 1 else 1.0
    dz = float(z_axis[1] - z_axis[0]) if len(z_axis) > 1 else 1.0

    # Estimate dark cavity / outer-cortex floor inside target (25th percentile handles
    # both anechoic heart chambers and organs with bright central cores like the renal sinus)
    dist_norm_in = np.hypot(
        (x_grid_mm - target.cx_mm) / max(target.inner_rx_mm, 1.0),
        (z_grid_mm - target.cz_mm) / max(target.inner_rz_mm, 1.0),
    )
    lumen_core = img[dist_norm_in <= 0.78]
    lumen_floor = float(np.percentile(lumen_core, 25)) if lumen_core.size else 15.0

    # Search radii from 45% of inner radius to outer_radius + 4 mm
    r_in_nom = 0.5 * (target.inner_rx_mm + target.inner_rz_mm)
    r_out_nom = 0.5 * (target.outer_rx_mm + target.outer_rz_mm)
    r_min = max(r_in_nom * 0.45, 2.0)
    r_max = r_out_nom + 5.0
    radii = np.linspace(r_min, r_max, 72)

    angles_deg = np.linspace(0.0, 360.0, n_spokes, endpoint=False).tolist()
    gt_x_mm: list[float] = []
    gt_z_mm: list[float] = []
    det_x_mm: list[float | None] = []
    det_z_mm: list[float | None] = []
    detected_flags: list[bool] = []
    detected_radii: list[float] = []
    gt_radii: list[float] = []

    for ang_d in angles_deg:
        th = math.radians(ang_d)
        ct, st = math.cos(th), math.sin(th)
        r_gt = 1.0 / math.hypot(ct / target.inner_rx_mm, st / target.inner_rz_mm)
        r_gt_out = 1.0 / math.hypot(ct / target.outer_rx_mm, st / target.outer_rz_mm)
        gt_radii.append(r_gt)
        gt_x_mm.append(float(target.cx_mm + r_gt * ct))
        gt_z_mm.append(float(target.cz_mm + r_gt * st))

        sx = target.cx_mm + radii * ct
        sz = target.cz_mm + radii * st
        col_f = (sx - x_axis[0]) / dx
        row_f = (sz - z_axis[0]) / dz
        profile = ndimage.map_coordinates(img, [row_f, col_f], order=1, mode="nearest")

        # Evaluate full wall integrity across the anatomical wall band [r_in, r_out]
        wall_band = (radii >= r_gt * 0.88) & (radii <= r_gt_out * 1.08)
        band_prof = profile[wall_band]
        band_rad = radii[wall_band]
        if band_prof.size == 0:
            detected_flags.append(False)
            det_x_mm.append(None)
            det_z_mm.append(None)
            detected_radii.append(0.0)
            continue

        # Require BOTH strong wall peak AND consistent wall mean (detects rib shadows & lateral dropout!)
        peak_idx = int(np.argmax(band_prof))
        peak_val = float(band_prof[peak_idx])
        wall_mean = float(np.mean(band_prof))
        contrast = wall_mean - lumen_floor

        if contrast >= wall_contrast_threshold_bmode and peak_val >= 85.0:
            # Locate endocardial inner rising edge
            edge_level = lumen_floor + 0.45 * (peak_val - lumen_floor)
            pre_peak = band_prof[: peak_idx + 1]
            crossings = np.where(pre_peak >= edge_level)[0]
            edge_idx = int(crossings[0]) if crossings.size else peak_idx
            r_det = float(band_rad[edge_idx])
            detected_flags.append(True)
            det_x_mm.append(float(target.cx_mm + r_det * ct))
            det_z_mm.append(float(target.cz_mm + r_det * st))
            detected_radii.append(r_det)
        else:
            detected_flags.append(False)
            det_x_mm.append(None)
            det_z_mm.append(None)
            detected_radii.append(0.0)

    wall_completeness = 100.0 * sum(detected_flags) / max(n_spokes, 1)

    # Compute pixelwise Dice Similarity Coefficient on the actual grid!
    # A pixel at polar angle theta is inside the segmented chamber iff its spoke detected
    # a real wall AND r <= r_det(theta) (missed walls break containment / shrink detected area!).
    ang_grid = (np.degrees(np.arctan2(z_grid_mm - target.cz_mm, x_grid_mm - target.cx_mm)) % 360.0)
    spoke_idx = np.floor(ang_grid / (360.0 / n_spokes)).astype(int) % n_spokes
    r_grid = np.hypot(x_grid_mm - target.cx_mm, z_grid_mm - target.cz_mm)

    det_r_arr = np.asarray(detected_radii, dtype=float)
    det_flag_arr = np.asarray(detected_flags, dtype=bool)

    gt_mask = dist_norm_in <= 1.0
    seg_mask = det_flag_arr[spoke_idx] & (r_grid <= det_r_arr[spoke_idx])

    inter = float(np.sum(gt_mask & seg_mask))
    denom = float(np.sum(gt_mask) + np.sum(seg_mask))
    dice = (2.0 * inter / denom) if denom > 0 else 0.0

    # Mean boundary error on detected spokes (penalize undetected spokes by r_in_nom * 0.5)
    errors = []
    for flag, r_d, r_g in zip(detected_flags, detected_radii, gt_radii):
        if flag:
            errors.append(abs(r_d - r_g))
        else:
            errors.append(r_g * 0.55)
    mean_err = float(np.mean(errors)) if errors else 0.0

    pixel_area_cm2 = abs(dx * dz) * 1e-2  # mm^2 -> cm^2
    return SegmentationResult(
        angles_deg=angles_deg,
        detected_x_mm=det_x_mm,
        detected_z_mm=det_z_mm,
        gt_x_mm=gt_x_mm,
        gt_z_mm=gt_z_mm,
        wall_detected_flags=detected_flags,
        wall_completeness_pct=wall_completeness,
        dice_score=dice,
        mean_boundary_error_mm=mean_err,
        segmented_area_cm2=float(np.sum(seg_mask)) * pixel_area_cm2,
        gt_area_cm2=float(np.sum(gt_mask)) * pixel_area_cm2,
    )


def measure_psf_fwhm_mm(
    envelope: np.ndarray,
    x_grid_mm: np.ndarray,
    z_grid_mm: np.ndarray,
    target_xy_mm: tuple[float, float],
    search_radius_mm: float = 4.0,
) -> tuple[float | None, float | None]:
    """Measure -6 dB (half-amplitude) axial and lateral FWHM around an isolated point target."""
    tx, tz = target_xy_mm
    mask = np.hypot(x_grid_mm - tx, z_grid_mm - tz) <= search_radius_mm
    if not np.any(mask):
        return None, None
    masked = np.where(mask, envelope, -1.0)
    peak_r, peak_c = np.unravel_index(int(np.argmax(masked)), envelope.shape)
    peak_val = float(envelope[peak_r, peak_c])
    if peak_val <= 0:
        return None, None

    half = peak_val * 0.5  # -6 dB in amplitude

    def _fwhm_1d(coords: np.ndarray, profile: np.ndarray, center_idx: int) -> float | None:
        above = profile >= half
        if not above[center_idx]:
            return None
        left = center_idx
        while left > 0 and above[left - 1]:
            left -= 1
        right = center_idx
        while right < len(profile) - 1 and above[right + 1]:
            right += 1
        # Linear sub-pixel interpolation on edges
        x_left = float(coords[left])
        if left > 0 and profile[left] != profile[left - 1]:
            frac = (half - profile[left - 1]) / (profile[left] - profile[left - 1])
            x_left = float(coords[left - 1] + frac * (coords[left] - coords[left - 1]))
        x_right = float(coords[right])
        if right < len(profile) - 1 and profile[right] != profile[right + 1]:
            frac = (half - profile[right]) / (profile[right + 1] - profile[right])
            x_right = float(coords[right] + frac * (coords[right + 1] - coords[right]))
        return max(abs(x_right - x_left), 0.05)

    axial_fwhm = _fwhm_1d(z_grid_mm[:, peak_c], envelope[:, peak_c], peak_r)
    lateral_fwhm = _fwhm_1d(x_grid_mm[peak_r, :], envelope[peak_r, :], peak_c)
    return axial_fwhm, lateral_fwhm


def evaluate_image_quality(
    envelope: np.ndarray,
    bmode: np.ndarray,
    x_grid_mm: np.ndarray,
    z_grid_mm: np.ndarray,
    target: TargetOrganSpec,
    measure_psf: bool = False,
) -> tuple[ImageQualityMetrics, SegmentationResult]:
    """Compute objective contrast, gCNR, speckle SNR, PSF FWHM, and 360° segmentation."""
    seg = segment_target_organ_360(bmode, x_grid_mm, z_grid_mm, target)

    d_in = np.hypot(
        (x_grid_mm - target.cx_mm) / max(target.inner_rx_mm, 1.0),
        (z_grid_mm - target.cz_mm) / max(target.inner_rz_mm, 1.0),
    )
    d_out = np.hypot(
        (x_grid_mm - target.cx_mm) / max(target.outer_rx_mm, 1.0),
        (z_grid_mm - target.cz_mm) / max(target.outer_rz_mm, 1.0),
    )

    # Use outer cortex/lumen annulus (0.50..0.82) when organ has an echogenic central core (e.g. kidney sinus)
    is_kidney = "kidney" in target.label.lower()
    lumen_mask = ((d_in >= 0.52) & (d_in <= 0.84)) if is_kidney else (d_in <= 0.72)
    wall_mask = (d_in >= 0.96) & (d_out <= 1.08)
    bg_mask = (d_out >= 1.25) & (d_out <= 1.75)

    env = np.asarray(envelope, dtype=float)
    lumen_env = env[lumen_mask]
    wall_env = env[wall_mask]
    bg_env = env[bg_mask] if np.any(bg_mask) else wall_env

    # Log-domain dB arrays for clinical CR / CNR / gCNR
    vmax = float(np.max(env)) if env.size else 1.0
    eps = max(vmax * 1e-4, 1e-12)
    env_db = 20.0 * np.log10(np.maximum(env, eps) / max(vmax, 1e-12))

    mu_l = float(np.mean(lumen_env)) if lumen_env.size else eps
    mu_w = float(np.mean(wall_env)) if wall_env.size else eps
    cr_db = float(20.0 * np.log10(max(mu_w, eps) / max(mu_l, eps)))

    l_db = env_db[lumen_mask]
    w_db = env_db[wall_mask]
    cnr = (
        float(abs(np.mean(w_db) - np.mean(l_db)) / math.sqrt(np.var(w_db) + np.var(l_db) + 1e-9))
        if (l_db.size and w_db.size)
        else 0.0
    )
    gcnr = compute_gcnr(w_db, l_db)

    # Speckle SNR = mu / sigma in linear envelope of tissue background
    speckle_snr = (
        float(np.mean(bg_env) / (np.std(bg_env) + 1e-12))
        if bg_env.size > 16
        else 0.0
    )

    psf_ax: float | None = None
    psf_lat: float | None = None
    psf_iso: float | None = None
    if measure_psf and target.point_targets_mm:
        ax_vals, lat_vals = [], []
        for pt in target.point_targets_mm:
            ax, lat = measure_psf_fwhm_mm(env, x_grid_mm, z_grid_mm, pt)
            if ax is not None and lat is not None:
                ax_vals.append(ax)
                lat_vals.append(lat)
        if ax_vals:
            psf_ax = float(np.mean(ax_vals))
            psf_lat = float(np.mean(lat_vals))
            psf_iso = psf_lat / max(psf_ax, 1e-3)

    metrics = ImageQualityMetrics(
        contrast_ratio_db=cr_db,
        cnr=cnr,
        gcnr=gcnr,
        speckle_snr=speckle_snr,
        wall_completeness_pct=seg.wall_completeness_pct,
        dice_score=seg.dice_score,
        mean_boundary_error_mm=seg.mean_boundary_error_mm,
        psf_axial_fwhm_mm=psf_ax,
        psf_lateral_fwhm_mm=psf_lat,
        psf_isotropy_ratio=psf_iso,
    )
    return metrics, seg
