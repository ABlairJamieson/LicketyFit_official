import pytest
import numpy as np

from scripts.analyze_wcsim_postfit import (
    join_results, plot, plot_hits, plot_selected_truth, timing_histograms, truth_pairs,
)


def test_hit_plot_replays_window_including_trigger_offsets(tmp_path):
    source = tmp_path / "original.npz"
    np.savez(source, digi_hit_pmt=[[1, 2, 3, 4]], digi_hit_charge=[[1, 2, 3, 4]],
             digi_hit_time=[[-20, 0, 40, 50]], digi_hit_trigger=[[0, 1, 1, 1]],
             trigger_time=[[0, 100]])
    rows = [dict(input_file=str(source), event_index=0, pass_charge=True,
                 pass_prompt=True, pass_cuts=True, status="prompt",
                 time_mode="trigger_plus", prompt_start_ns=100, prompt_pmts=2,
                 prompt_digits=2, prompt_charge=5, total_charge=10, total_pmts=4,
                 total_digits=4, fit_accepted=True, selected=True, truth_direction_z=-.4,
                 fit_cz=.5, truth_vertex_z_cm=-100., fit_z=-1200.,
                 pion_kinetic_energy_mev=250.)]
    timing = timing_histograms(rows, source, 50)
    np.testing.assert_array_equal(timing[1].sum(axis=1), [4, 2])
    with pytest.raises(ValueError, match="does not reproduce"):
        timing_histograms(rows, source, 51)
    plot(rows, tmp_path)
    plot_hits(rows, tmp_path, 1500, 50, timing)
    plot_selected_truth(rows, tmp_path, 1500, 50, 1)
    np.testing.assert_array_equal(
        truth_pairs(rows, "truth_vertex_z_cm", "fit_z", 10), [[-1000, -1200]])
    assert (tmp_path / "postfit_hit_cuts.png").stat().st_size > 0
    assert (tmp_path / "postfit_truth_selected.png").stat().st_size > 0
    assert (tmp_path / "postfit_prompt_vs_truth_energy.png").stat().st_size > 0


def test_postfit_joins_by_source_index_and_keeps_cuts_separate(tmp_path):
    source = str(tmp_path / "original.npz")
    fits = {"metadata": {"input_file": source}, "source_event_index": [8, 3, 5],
            "fit_accepted": [True, False, True], "cz": [-.5, 0., .5]}
    topology = [dict(input_file=source, event_index=i, total_charge=q,
                     prompt_pmts=n, status=status)
                for i, q, n, status in [(3, 50, 8, "prompt"), (5, 1500, "", "fails_charge"),
                                         (8, 100, 2, "prompt")]]
    rows = join_results(fits, topology, min_prompt_pmts=2)
    assert [r["event_index"] for r in rows] == [8, 3, 5]
    assert [r["selected"] for r in rows] == [True, False, False]
    assert [r["pass_prompt"] for r in rows] == [True, True, False]
    assert rows[0]["fit_cz"] == -.5
    with pytest.raises(ValueError, match="Missing topology"):
        join_results(fits, topology[:2])
    with pytest.raises(ValueError, match="looser"):
        join_results(fits, topology, charge_max=1501)


def test_truth_and_prompt_cut_boundaries(tmp_path):
    source = str(tmp_path / "original.npz")
    fixtures = [(211, 75, 11), (-211, 76, 11), (211, 76, 10), (22, 76, 11),
                (211, "", 11)]
    fits = {"metadata": {"input_file": source}, "source_event_index": list(range(len(fixtures))),
            "fit_accepted": [True] * len(fixtures)}
    topology = [dict(input_file=source, event_index=i, total_charge=100,
                     prompt_pmts=n, status="prompt", primary_pid=pid,
                     pion_kinetic_energy_mev=ke)
                for i, (pid, ke, n) in enumerate(fixtures)]
    rows = join_results(fits, topology, min_prompt_pmts=11, pion_ke_min=75)
    assert [row["selected"] for row in rows] == [False, True, False, False, False]


def test_skim_join_uses_export_indices_and_keeps_original_entry(tmp_path):
    fits = {"metadata": {"input_file": str(tmp_path / "licketyfit_pi_plus.npz")},
            "source_event_index": [1, 0], "fit_accepted": [True, False]}
    rows = [dict(input_file="original.npz", event_index=entry,
                 licketyfit_event_index=index, sample=sample, status="prompt",
                 total_charge=120, prompt_pmts=20)
            for sample, index, entry in [("pi+", 0, 4), ("pi-", 0, 3), ("pi+", 1, 7)]]
    joined = join_results(fits, rows, skim_sample="pi+")
    assert [(r["fit_input_event_index"], r["event_index"]) for r in joined] == [(1, 7), (0, 4)]
