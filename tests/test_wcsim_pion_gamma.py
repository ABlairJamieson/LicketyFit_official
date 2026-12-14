import csv
import json
import sys

import numpy as np

from LicketyFit.RingVertex import LIGHT_SPEED_CM_NS, fit_ring_vertex
from scripts.study_wcsim_pion_gamma import PION_MASS_MEV, cone_metrics, main, measure


def test_three_seed_fit_moves_vertex_and_recovers_backward_axis():
    rng = np.random.default_rng(17)
    vertex = np.array([12., -7., -49.])
    axis = np.array([.6, 0., -.8])
    u, v = np.array([0., 1., 0.]), np.cross(axis, [0., 1., 0.])
    phi = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    theta = np.radians(38.)
    rays = np.cos(theta) * axis + np.sin(theta) * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)
    distances = rng.uniform(45., 100., len(phi))
    fit = fit_ring_vertex(vertex + distances[:, None] * rays,
                          200. + distances / LIGHT_SPEED_CM_NS,
                          ([-160.] * 3, [160.] * 3), cone_metrics)
    assert fit["free_ring_status"] == "converged"
    assert fit["free_ring_score"] < fit["free_ring_seed_score"]
    np.testing.assert_allclose([fit[f"free_ring_vertex_{k}_cm"] for k in "xyz"], vertex, atol=1e-4)
    np.testing.assert_allclose([fit[f"free_ring_axis_{k}"] for k in "xyz"], axis, atol=1e-5)


def test_cone_recovers_angle_axis_and_coverage():
    phi = np.arange(16) * 2 * np.pi / 16
    theta = np.radians(39)
    rays = np.column_stack((np.sin(theta) * np.cos(phi),
                            np.sin(theta) * np.sin(phi),
                            np.full(phi.size, np.cos(theta))))
    result = cone_metrics(rays)
    np.testing.assert_allclose(result["ring_axis_z"], 1)
    np.testing.assert_allclose(result["ring_opening_deg"], 39)
    assert result["ring_rms_deg"] < 1e-10
    np.testing.assert_allclose(result["ring_coverage_deg"], 337.5)
    assert cone_metrics(rays[:3]) == {}


def test_prefilter_precedes_prompt_cut_and_trigger_offsets_are_applied_once():
    event = {
        "digi_hit_pmt": [1, 1, 2, 3],
        "digi_hit_charge": [100, 200, 300, 900],
        "digi_hit_time": [0, 10, 49, 0],
        "digi_hit_trigger": [0, 0, 0, 1],
        "trigger_time": [0, 50],
    }
    geometry = {1: [0, 0, 1], 2: [0, 0, -1]}
    failed = measure(event, None, geometry, np.zeros(3), 1500, 50, "auto")
    assert failed["status"] == "fails_charge"
    row = measure(event, None, geometry, np.zeros(3), 1501, 50, "auto", prompt_anchor="first-hit")
    assert row["total_charge"] == 1500
    assert row["prompt_charge"] == 600
    assert row["prompt_digits"] == 3
    assert row["prompt_pmts"] == 2
    assert row["timed_pmts"] == row["total_pmts"] == 3
    assert row["forward_hit_fraction"] == 0.5
    assert row["mean_direction_z"] is None

    timing = {}
    clocks = {}
    late = dict(event, digi_hit_time=[0, 10, 51, 1000])
    late_row = measure(late, None, geometry, np.zeros(3), 1501, 50, "auto", timing, clocks,
                       prompt_anchor="first-hit")
    assert late_row["first_to_densest_ns"] == 10
    assert late_row["densest_window_pmts"] == 2
    counts = timing["2+ timed PMTs overall"]
    assert (counts[0], counts[10], counts[-1], counts.sum()) == (1, 1, 1, 4)
    selected = measure(late, None, geometry, np.zeros(3), 1501, 50, "auto")
    assert selected["first_hit_window_pmts"] == 1
    assert selected["prompt_start_ns"] == 10
    assert selected["prompt_pmts"] == selected["densest_window_pmts"] == 2
    assert selected["prompt_charge"] == 500


def test_tight_window_keeps_the_original_burst_start():
    event = dict(digi_hit_pmt=[0, 1, 2, 3, 4, 5], digi_hit_charge=[1] * 6,
                 digi_hit_time=[100, 115, 120, 135, 136, 137])
    geometry = {i: np.array([1, i, 0]) for i in range(6)}
    exported = {}
    tight = measure(event, None, geometry, np.zeros(3), 1500, 20, "raw",
                    fit_hits=exported, anchor_search_ns=50)
    assert tight["prompt_start_ns"] == 100
    assert tight["densest_window_pmts"] == 6
    assert tight["prompt_pmts"] == 2
    np.testing.assert_array_equal(exported["digi_hit_time"], [0, 15])
    moved = measure(event, None, geometry, np.zeros(3), 1500, 20, "raw")
    assert moved["prompt_start_ns"] == 120


def test_three_sample_pilot_writes_cutflow_and_plots(tmp_path, monkeypatch):
    source = tmp_path / "digits.npz"
    np.savez(source, digi_hit_pmt=[[0, 1, 2, 3], [0, 1, 2, 3]],
             digi_hit_charge=[[1, 1, 1, 1], [500, 500, 500, 500]],
             digi_hit_time=[[0, 1, 2, 3], [0, 1, 2, 3]],
             pid=[211, 211], energy=[PION_MASS_MEV + 200, PION_MASS_MEV + 400],
             direction=[[0, 0, 2], [1, 0, 0]])
    geo = tmp_path / "geometry.txt"
    geo.write_text("header\n" * 5 + "1 0 1 1 0 1\n2 0 2 0 1 1\n"
                   "3 0 3 -1 0 1\n4 0 4 0 -1 1\n")
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "study", "--pi-plus", str(source), "--pi-minus", str(source),
        "--gamma", str(source), "--geofile", str(geo), "--vertex-cm",
            "0", "0", "0", "--export-licketyfit-input", "--output-dir", str(output),
    ])
    assert main() == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["cutflow"]["gamma"] == {
        "scanned": 2, "passes_charge": 1, "has_prompt_hits": 1, "has_ring_fit": 1,
    }
    with (output / "event_topology.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert rows[0]["licketyfit_event_index"] == "0"
    assert rows[1]["licketyfit_event_index"] == ""
    with np.load(output / "licketyfit_pi_plus.npz", allow_pickle=True) as fit_input:
        assert len(fit_input["digi_hit_pmt"]) == 1
        np.testing.assert_array_equal(fit_input["digi_hit_pmt"][0], [0, 1, 2, 3])
        np.testing.assert_array_equal(fit_input["digi_hit_time"][0], [0, 1, 2, 3])
    np.testing.assert_allclose(float(rows[0]["pion_kinetic_energy_mev"]), 200)
    assert rows[1]["prompt_pmts"] == ""
    assert (output / "topology_1.png").stat().st_size > 0
    assert (output / "ring_correlations.png").stat().st_size > 0
    assert (output / "charge_multiplicity_timing.png").stat().st_size > 0
    assert (output / "pion_truth_energy_vs_hits.png").stat().st_size > 0
    assert float(rows[0]["truth_direction_z"]) == 1
    assert (output / "pion_truth_direction.png").stat().st_size > 0
    assert (output / "prompt_clock_pi_plus.png").stat().st_size > 0
    assert (output / "pion_truth_ring_axis.png").stat().st_size > 0
