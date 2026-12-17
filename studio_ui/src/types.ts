export type PhantomId =
  | 'heart_short_axis'
  | 'plax_long_axis'
  | 'a4c_four_chamber'
  | 'abdominal_aorta_liver'
  | 'ruq_liver_kidney'
  | 'isotropic_psf_cyst';

export interface Occluder {
  label: string;
  cx_mm: number;
  cz_mm: number;
  rx_mm: number;
  rz_mm: number;
  angle_deg: number;
  extra_attenuation_db_cm_mhz: number;
  kind: string;
}

export interface TargetSpec {
  label: string;
  cx_mm: number;
  cz_mm: number;
  inner_rx_mm: number;
  inner_rz_mm: number;
  outer_rx_mm: number;
  outer_rz_mm: number;
  point_targets_mm: [number, number][];
}

export interface PodPose {
  pod_id: number;
  cx_mm: number;
  cz_mm: number;
  aim_angle_deg: number;
  ux: [number, number];
  uz: [number, number];
  aperture_mm: number;
  element_x_mm: number[];
  element_z_mm: number[];
}

export interface PodSpecInfo {
  pod_id: number;
  arc_angle_deg: number;
  motor_tilt_deg: number;
  motor_shift_mm: number;
  motor_depth_mm: number;
  fc_mhz: number;
  nelements: number;
  pitch_mm: number;
  sequence: string;
  n_angles: number;
  enabled: boolean;
}

export interface ImageQualityMetrics {
  contrast_ratio_db: number;
  cnr: number;
  gcnr: number;
  speckle_snr: number;
  wall_completeness_pct: number;
  dice_score: number;
  mean_boundary_error_mm: number;
  psf_axial_fwhm_mm: number | null;
  psf_lateral_fwhm_mm: number | null;
  psf_isotropy_ratio: number | null;
}

export interface SegmentationData {
  angles_deg: number[];
  detected_x_mm: (number | null)[];
  detected_z_mm: (number | null)[];
  gt_x_mm: number[];
  gt_z_mm: number[];
  wall_detected_flags: boolean[];
  wall_completeness_pct: number;
  dice_score: number;
  mean_boundary_error_mm: number;
  segmented_area_cm2: number;
  gt_area_cm2: number;
}

export interface PodViewResult {
  pod_spec: PodSpecInfo;
  pose: PodPose;
  rib_shadow_pct: number;
  runtime_s: number;
  bmode_png: string;
}

export interface BeltCompareResponse {
  phantom: {
    id: string;
    name: string;
    description: string;
    clinical_story: string;
    body_radius_mm: number;
    n_scatterers: number;
    occluders: Occluder[];
    target: TargetSpec;
    preview_scatterers: {
      x_mm: number[];
      z_mm: number[];
      rc: number[];
    };
  };
  grid_bounds_mm: {
    x_min: number;
    x_max: number;
    z_min: number;
    z_max: number;
  };
  handheld: {
    pose: PodPose;
    bmode_png: string;
    metrics: ImageQualityMetrics;
    segmentation: SegmentationData;
  };
  belt: {
    fusion_mode: string;
    bmode_png: string;
    coverage_png: string;
    metrics: ImageQualityMetrics;
    segmentation: SegmentationData;
    pods: PodViewResult[];
  };
  deltas: {
    gcnr_delta: number;
    cnr_delta: number;
    wall_completeness_delta: number;
    dice_delta: number;
    speckle_snr_delta: number;
  };
  total_runtime_s: number;
}

export interface MotorOptimizeResponse {
  pod_arc_angle_deg: number;
  optimal_motor_tilt_deg: number;
  baseline_tilt_deg: number;
  baseline_score: number;
  optimal_score: number;
  baseline_gcnr: number;
  optimal_gcnr: number;
  baseline_wall_pct: number;
  optimal_wall_pct: number;
  runtime_s: number;
  sweep: {
    motor_tilt_deg: number;
    acoustic_objective: number;
    gcnr: number;
    wall_completeness_pct: number;
    rib_shadow_pct: number;
  }[];
  baseline_bmode_png: string;
  optimal_bmode_png: string;
}

export interface Matrix3DResponse {
  topology: {
    id: string;
    description: string;
    elements_x_mm: number[];
    elements_y_mm: number[];
    width_mm: number;
    height_mm: number;
    aperture_x_mm: number;
    aperture_y_mm: number;
    fill_factor_pct: number;
  };
  hardware_metrics: {
    n_elements: number;
    fc_mhz: number;
    wavelength_mm: number;
    pitch_over_lambda: number;
    grating_lobe_onset_deg: number | null;
    est_rf_rate_mb_s: number;
    fwhm_axial_mm: number | null;
    fwhm_lateral_mm: number | null;
    fwhm_elevational_mm: number | null;
    peak_sidelobe_db: number | null;
  };
  slices: {
    xz_png: string;
    yz_png: string;
    xy_png: string;
    oblique_png: string;
    pfield_xz_png: string;
    pfield_yz_png: string;
  };
  bounds_mm: { x: [number, number]; y: [number, number]; z: [number, number] };
  slice_positions: {
    x_mm: number;
    y_mm: number;
    z_mm: number;
    oblique_pitch_deg: number;
    oblique_roll_deg: number;
  };
  scatterers_mm: { x: number[]; y: number[]; z: number[] };
  runtime_s: number;
}

export interface PresetsResponse {
  belt_presets: {
    id: PhantomId;
    code: string;
    category: string;
    title: string;
    subtitle: string;
    description: string;
    defaults: Record<string, unknown>;
  }[];
  matrix_topologies: { id: string; name: string; badge: string }[];
  physics_disclosure: {
    engine: string;
    strictly_modeled: string[];
    explicit_model_boundaries: string[];
  };
}
