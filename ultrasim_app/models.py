from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


BUILTIN_PROBES = [
    "L11-5V",
    "L12-3V",
    "C5-2V",
    "P4-2V",
    "PA4-2/20",
    "L9-4/38",
    "LA530",
    "L14-5/38",
    "L14-5W/60",
    "P6-3",
]

SCATTERER_PRESETS = [
    "point_targets",
    "speckle_box",
    "cyst_phantom",
    "flow_tube",
    "moving_pair",
]

TRANSMIT_MODES = ["focused", "plane", "circular"]
GRID_MODES = ["cartesian", "polar"]
APODIZATION_PRESETS = ["uniform", "hann", "hamming", "blackman", "custom"]
INTERPOLATION_METHODS = [
    "nearest",
    "linear",
    "quadratic",
    "lanczos3",
    "5points",
    "lanczos5",
]
WALL_FILTER_METHODS = ["none", "poly", "dct", "svd"]
FNUMBER_MODES = ["auto", "full", "explicit"]


@dataclass
class ScattererMap:
    name: str = "cyst_phantom"
    source: str = "preset"
    xs_mm: list[float] = field(default_factory=list)
    ys_mm: list[float] = field(default_factory=list)
    zs_mm: list[float] = field(default_factory=list)
    rc: list[float] = field(default_factory=list)
    vx_mm_s: list[float] = field(default_factory=list)
    vy_mm_s: list[float] = field(default_factory=list)
    vz_mm_s: list[float] = field(default_factory=list)


@dataclass
class ScattererPresetConfig:
    preset_name: str = "cyst_phantom"
    width_mm: float = 32.0
    depth_mm: float = 50.0
    meandist_mm: float = 0.25
    background_gain: float = 1.0
    cyst_radius_mm: float = 4.0
    cyst_center_x_mm: float = 0.0
    cyst_center_z_mm: float = 30.0
    tube_radius_mm: float = 3.5
    tube_center_x_mm: float = 0.0
    tube_center_z_mm: float = 28.0
    peak_velocity_mm_s: float = 160.0
    point_target_depths_mm: list[float] = field(
        default_factory=lambda: [18.0, 28.0, 40.0]
    )
    seed: int = 7


@dataclass
class ProbeConfig:
    mode: str = "builtin"
    builtin_name: str = "L11-5V"
    custom_name: str = "Manual linear array"
    nelements: int = 48
    fc_mhz: float = 7.6
    pitch_mm: float = 0.30
    width_mm: float = 0.27
    kerf_mm: float = 0.03
    bandwidth_pct: float = 77.0
    height_mm: float = 5.0
    focus_mm: float = 18.0
    radius_mm: float = 0.0
    sound_speed_m_s: float = 1540.0
    attenuation_db_cm_mhz: float = 0.0
    fs_multiplier: float = 8.0
    tx_cycles: float = 1.0
    tx_freq_sweep_mhz: float = 0.0
    baffle_mode: str = "soft"
    baffle_alpha: float = 1.0
    custom_x_positions_mm: list[float] = field(default_factory=list)
    custom_z_positions_mm: list[float] = field(default_factory=list)
    custom_rx_delay_us: list[float] = field(default_factory=list)


@dataclass
class TransmitConfig:
    mode: str = "focused"
    focus_x_mm: float = 0.0
    focus_z_mm: float = 35.0
    plane_tilt_deg: float = 0.0
    circular_tilt_deg: float = 0.0
    circular_width_deg: float = 60.0
    apodization: str = "hann"
    custom_apodization: list[float] = field(default_factory=list)
    repetitions: int = 1
    prf_hz: float = 4000.0
    t0_us: float = 0.0
    passive_imaging: bool = False


@dataclass
class GridConfig:
    mode: str = "cartesian"
    nx: int = 144
    nz: int = 220
    x_min_mm: float = -18.0
    x_max_mm: float = 18.0
    z_min_mm: float = 5.0
    z_max_mm: float = 60.0
    polar_width_deg: float = 60.0
    pressure_samples: int = 160


@dataclass
class ReconstructionConfig:
    interpolation: str = "linear"
    dynamic_range_db: float = 40.0
    fnumber_mode: str = "auto"
    fnumber_value: float = 1.7
    rx_angle_deg: float = 0.0
    use_virtual_source: bool = False
    apply_tgc: bool = True
    compute_pressure_field: bool = True
    quick_pressure_field: bool = False


@dataclass
class DopplerConfig:
    enabled: bool = True
    wall_filter_method: str = "none"
    wall_filter_order: int = 1
    spatial_average_x: int = 5
    spatial_average_z: int = 5
    lag: int = 1
    gate_x_mm: float = 0.0
    gate_z_mm: float = 35.0
    gate_radius_mm: float = 1.5
    spectral_window: int = 16
    spectral_overlap: int = 8


@dataclass
class AdvancedOptionsConfig:
    dB_threshold_db: float = -80.0
    frequency_step_scale: float = 1.0
    element_splitting: int = 0
    full_frequency_directivity: bool = False


@dataclass
class AppScenario:
    version: int = 1
    title: str = "PyMUST desktop scenario"
    scatterer_preset: ScattererPresetConfig = field(default_factory=ScattererPresetConfig)
    scatterers: ScattererMap = field(default_factory=ScattererMap)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    transmit: TransmitConfig = field(default_factory=TransmitConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)
    doppler: DopplerConfig = field(default_factory=DopplerConfig)
    advanced: AdvancedOptionsConfig = field(default_factory=AdvancedOptionsConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AppScenario":
        def build(dataclass_type: type[Any], data: dict[str, Any]) -> Any:
            return dataclass_type(**data)

        return cls(
            version=payload.get("version", 1),
            title=payload.get("title", "PyMUST desktop scenario"),
            scatterer_preset=build(
                ScattererPresetConfig, payload.get("scatterer_preset", {})
            ),
            scatterers=build(ScattererMap, payload.get("scatterers", {})),
            probe=build(ProbeConfig, payload.get("probe", {})),
            transmit=build(TransmitConfig, payload.get("transmit", {})),
            grid=build(GridConfig, payload.get("grid", {})),
            reconstruction=build(
                ReconstructionConfig, payload.get("reconstruction", {})
            ),
            doppler=build(DopplerConfig, payload.get("doppler", {})),
            advanced=build(AdvancedOptionsConfig, payload.get("advanced", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "AppScenario":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

