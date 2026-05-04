from __future__ import annotations

import unittest

from ultrasim_app.backend import create_scatterer_map, run_simulation
from ultrasim_app.models import AppScenario


class BackendSmokeTests(unittest.TestCase):
    def test_generates_scatterer_preset(self) -> None:
        scenario = AppScenario()
        scenario.scatterer_preset.preset_name = "cyst_phantom"
        create_scatterer_map(scenario)
        self.assertGreater(len(scenario.scatterers.xs_mm), 100)
        self.assertEqual(len(scenario.scatterers.xs_mm), len(scenario.scatterers.zs_mm))
        self.assertEqual(len(scenario.scatterers.xs_mm), len(scenario.scatterers.rc))

    def test_small_bmode_pipeline(self) -> None:
        scenario = AppScenario()
        scenario.scatterer_preset.preset_name = "point_targets"
        scenario.scatterer_preset.point_target_depths_mm = [15.0, 25.0, 35.0]
        create_scatterer_map(scenario)

        scenario.probe.mode = "builtin"
        scenario.probe.builtin_name = "P4-2V"
        scenario.probe.nelements = 16
        scenario.grid.nx = 48
        scenario.grid.nz = 72
        scenario.grid.x_min_mm = -15.0
        scenario.grid.x_max_mm = 15.0
        scenario.grid.z_min_mm = 5.0
        scenario.grid.z_max_mm = 45.0
        scenario.reconstruction.compute_pressure_field = False
        scenario.advanced.element_splitting = 1
        scenario.advanced.dB_threshold_db = -40.0
        scenario.transmit.repetitions = 1
        scenario.doppler.enabled = False

        result = run_simulation(scenario)
        self.assertEqual(result.bmode.shape, (scenario.grid.nz, scenario.grid.nx))
        self.assertEqual(result.beamformed_iq.shape, (scenario.grid.nz, scenario.grid.nx))
        self.assertGreater(result.rf.shape[0], 10)

    def test_small_doppler_pipeline(self) -> None:
        scenario = AppScenario()
        scenario.scatterer_preset.preset_name = "moving_pair"
        create_scatterer_map(scenario)

        scenario.probe.mode = "builtin"
        scenario.probe.builtin_name = "P4-2V"
        scenario.probe.nelements = 1
        scenario.probe.tx_cycles = 10.0
        scenario.grid.nx = 24
        scenario.grid.nz = 40
        scenario.grid.x_min_mm = -6.0
        scenario.grid.x_max_mm = 6.0
        scenario.grid.z_min_mm = 20.0
        scenario.grid.z_max_mm = 55.0
        scenario.reconstruction.compute_pressure_field = False
        scenario.advanced.element_splitting = 1
        scenario.advanced.dB_threshold_db = -35.0
        scenario.transmit.repetitions = 12
        scenario.transmit.prf_hz = 1200.0
        scenario.transmit.focus_z_mm = 35.0
        scenario.doppler.enabled = True
        scenario.doppler.wall_filter_method = "poly"
        scenario.doppler.wall_filter_order = 0
        scenario.doppler.spatial_average_x = 1
        scenario.doppler.spatial_average_z = 1
        scenario.doppler.gate_z_mm = 35.0
        scenario.doppler.gate_radius_mm = 2.0
        scenario.doppler.spectral_window = 8
        scenario.doppler.spectral_overlap = 4

        result = run_simulation(scenario)
        self.assertIsNotNone(result.doppler_velocity)
        self.assertIsNotNone(result.spectral_power)
        self.assertEqual(result.beamformed_stack.shape[2], scenario.transmit.repetitions)


if __name__ == "__main__":
    unittest.main()
