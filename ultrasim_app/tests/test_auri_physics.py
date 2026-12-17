from __future__ import annotations

import unittest

from fastapi.testclient import TestClient
import numpy as np
import pymust

from ultrasim_app.backend import create_scatterer_map, run_simulation
from ultrasim_app.models import AppScenario
from ultrasim_app.physics.accelerated import build_transmit_sequence, simus_batch_2d
from ultrasim_app.physics.belt import (
    run_handheld_vs_belt_comparison,
    run_micro_motor_auto_aim,
)
from ultrasim_app.physics.matrix3d import run_matrix3d_simulation
from ultrasim_app.physics.phantoms import build_phantom_by_id
from ultrasim_app.physics.pymust_compat import build_linear_or_convex_param, clone_options
from ultrasim_app.studio_api import app


class AuriPhysicsTests(unittest.TestCase):
    def test_batched_kernel_matches_stock_pymust_simus(self) -> None:
        param = build_linear_or_convex_param(
            fc_mhz=3.0, nelements=32, pitch_mm=0.30, width_mm=0.25, attenuation_db_cm_mhz=0.5
        )
        rng = np.random.default_rng(123)
        xs = rng.uniform(-0.015, 0.015, 200)
        zs = rng.uniform(0.015, 0.060, 200)
        rc = rng.normal(0.0, 1.0, 200)
        delays_list, _, _ = build_transmit_sequence(param, "cpwc", n_angles=5, max_angle_deg=12.0)
        opt = clone_options()
        opt.dBThresh = -45.0

        rf_batch = simus_batch_2d(xs, zs, rc, delays_list, param, options=opt)
        # Outermost angles (-12 and +12 deg) share exact max_tx_delay -> exact same Nf/nf
        for idx in (0, 4):
            rf_ref, _ = pymust.simus(xs, zs, rc, delays_list[idx], param.copy(), clone_options(opt))
            got = rf_batch[: rf_ref.shape[0], :, idx]
            rel_err = float(np.linalg.norm(got - rf_ref) / (np.linalg.norm(rf_ref) + 1e-12))
            self.assertLess(rel_err, 5e-4)

    def test_legacy_custom_curved_probe_no_longer_crashes(self) -> None:
        sc = AppScenario()
        sc.scatterer_preset.preset_name = "point_targets"
        create_scatterer_map(sc)
        sc.probe.mode = "custom"
        sc.probe.nelements = 16
        angles = np.linspace(-0.2, 0.2, 16)
        sc.probe.custom_x_positions_mm = (50.0 * np.sin(angles)).tolist()
        sc.probe.custom_z_positions_mm = (50.0 * (1.0 - np.cos(angles))).tolist()
        sc.reconstruction.compute_pressure_field = False
        sc.grid.nx, sc.grid.nz = 40, 48
        sc.advanced.dB_threshold_db = -35.0
        res = run_simulation(sc)
        self.assertEqual(res.bmode.shape, (48, 40))

    def test_abdominal_belt_outperforms_handheld_on_aorta_dissection(self) -> None:
        ph = build_phantom_by_id("abdominal_aorta_liver", enable_ribs=True, density_scale=0.6)
        res = run_handheld_vs_belt_comparison(
            ph, n_pods=5, nelements=32, n_angles=5, nx=96, nz=96, db_threshold_db=-40.0
        )
        self.assertGreater(res.belt_metrics.gcnr, res.handheld_metrics.gcnr)
        self.assertGreater(
            res.belt_metrics.wall_completeness_pct, res.handheld_metrics.wall_completeness_pct
        )

    def test_heart_belt_improves_gcnr_and_speckle_snr(self) -> None:
        ph = build_phantom_by_id("heart_short_axis", enable_ribs=True, density_scale=0.6)
        res = run_handheld_vs_belt_comparison(
            ph, n_pods=5, nelements=32, n_angles=5, nx=96, nz=96, db_threshold_db=-40.0
        )
        self.assertGreater(res.belt_metrics.gcnr, res.handheld_metrics.gcnr)
        self.assertGreater(res.belt_metrics.speckle_snr, res.handheld_metrics.speckle_snr)

    def test_new_clinical_manachim_views_plax_a4c_ruq(self) -> None:
        for pid in ("plax_long_axis", "a4c_four_chamber", "ruq_liver_kidney"):
            ph = build_phantom_by_id(pid, enable_ribs=True, density_scale=0.55)
            res = run_handheld_vs_belt_comparison(
                ph, n_pods=5, nelements=32, n_angles=5, nx=96, nz=96, db_threshold_db=-40.0
            )
            self.assertGreater(
                res.belt_metrics.wall_completeness_pct,
                res.handheld_metrics.wall_completeness_pct,
                f"Expected belt to improve Wall360 on {pid}",
            )
            self.assertGreater(
                res.belt_metrics.gcnr,
                res.handheld_metrics.gcnr,
                f"Expected belt to improve gCNR on {pid}",
            )

    def test_micro_motor_auto_aim(self) -> None:
        ph = build_phantom_by_id("heart_short_axis", enable_ribs=True, density_scale=0.5)
        out = run_micro_motor_auto_aim(
            ph, pod_arc_angle_deg=-26.0, tilt_sweep_deg=[-20.0, -10.0, 0.0, 10.0, 20.0], nx=64, nz=64
        )
        self.assertGreaterEqual(out["optimal_score"], out["baseline_score"])
        self.assertEqual(len(out["sweep"]), 5)

    def test_matrix3d_topologies(self) -> None:
        for topo in ("dense_grid", "fermat_spiral", "multi_row_15d", "mills_cross", "row_column_rca"):
            res = run_matrix3d_simulation(
                topology=topo,
                phantom_id="psf_3d_points",
                nx=6,
                ny=6,
                n_sparse_elements=36,
                grid_n=36,
            )
            self.assertEqual(res.xz_bmode.shape, (36, 36))
            self.assertEqual(res.oblique_bmode.shape, (36, 36))
            self.assertIsNotNone(res.fwhm_axial_mm)
            self.assertIsNotNone(res.fwhm_lateral_mm)
            self.assertIsNotNone(res.fwhm_elevational_mm)

    def test_studio_api_endpoints(self) -> None:
        client = TestClient(app)

        r_health = client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_presets = client.get("/api/presets")
        self.assertEqual(r_presets.status_code, 200)
        self.assertGreaterEqual(len(r_presets.json()["belt_presets"]), 3)

        r_belt = client.post(
            "/api/belt/compare",
            json={
                "phantom_id": "heart_short_axis",
                "n_pods": 3,
                "nelements": 32,
                "n_angles": 5,
                "grid_size": 88,
            },
        )
        self.assertEqual(r_belt.status_code, 200, r_belt.text)
        data = r_belt.json()
        self.assertTrue(data["belt"]["bmode_png"].startswith("data:image/png;base64,"))
        self.assertEqual(len(data["belt"]["pods"]), 3)

        r_m3 = client.post(
            "/api/matrix3d/simulate",
            json={"topology": "fermat_spiral", "n_sparse_elements": 36, "grid_n": 36},
        )
        self.assertEqual(r_m3.status_code, 200, r_m3.text)
        self.assertTrue(r_m3.json()["slices"]["oblique_png"].startswith("data:image/png;base64,"))

        r_movie = client.post(
            "/api/explorer/wavefront-movie",
            json={"nelements": 16, "n_frames": 8},
        )
        self.assertEqual(r_movie.status_code, 200, r_movie.text)
        self.assertEqual(len(r_movie.json()["frames_png"]), 8)


if __name__ == "__main__":
    unittest.main()
