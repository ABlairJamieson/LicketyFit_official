import numpy as np

from scripts.display_pion_photon_truth import (
    composite_sources, inspect_event, render, render_composite, timing_diagnostic,
)


def test_composite_ranking_and_render(tmp_path):
    event = dict(track_id=[1, 2], track_pid=[211, 11], track_flag=[0, 0],
                 track_energy=[400, 30], track_dir=[[0, 0, -1], [0, 0, 1]],
                 track_start_position=[[0, 0, 0], [0, 0, 0]],
                 true_hit_pmt=np.array([1842, 1842, 1841, 1841]),
                 true_hit_parent=np.array([2, 2, 1, 99]))
    keep = np.ones(4, dtype=bool)
    _, votes, _, ranked = composite_sources(event, keep, "photons")
    assert ranked == [2, 1]
    assert votes[1841] == {1: 1, None: 1}
    assert composite_sources(event, keep, "energy")[3] == [1, 2]
    import matplotlib
    matplotlib.use("Agg")
    render_composite(411, event, tmp_path, DEFAULT_MAPPING_PATH, 1, None, "photons")
    assert (tmp_path / "entry_411_photon_composite.png").stat().st_size > 0


def test_timing_check_uses_trigger_adjusted_digit_clock():
    event = dict(digi_hit_pmt=[1, 2], digi_hit_time=[5, 10], digi_hit_charge=[1, 1],
                 digi_hit_trigger=[0, 0], trigger_time=[100],
                 true_hit_pmt=[1, 2], true_hit_time=[104, 140])
    status, residual, groups = timing_diagnostic(
        event, ["primary_pion", "muon_decay_compatible"], 105, 20, "trigger_plus", 0)
    assert residual.tolist() == [1, -30]
    assert status["matched_within_3_ns"] == 1
    assert groups["muon_decay_compatible"].tolist() == [35]
from scripts.plot_event import DEFAULT_MAPPING_PATH


def test_direction_and_photon_truth(tmp_path):
    event = dict(pid=211, direction=[0, 0, -1], track_id=[1, 2, 3, 3, 4],
                 track_pid=[211, 211, 11, 11, 13], track_parent=[0, 211, 211, 211, 0],
                 track_flag=[0, 0, 0, 0, -1], track_dir=[[0, 0, 1]] * 5)
    report, maps = inspect_event(event)
    assert report["direction_difference_deg"] == 180
    assert "photon_status" in report and not maps
    event.update(true_hit_pmt=[1842, 1842, 1841, 1841, 1841],
                 true_hit_parent=[1, 2, 3, 4, 99])
    report, maps = inspect_event(event)
    assert report["photon_counts_all_times"] == dict(primary_pion=1, secondaries=1, unclassified=3)
    render(411, maps, tmp_path, DEFAULT_MAPPING_PATH, 1, report)
    assert len(list(tmp_path.glob("entry_411_*.png"))) == 3
    assert not any(report["photon_counts_outside_display"].values())
    report, maps = inspect_event(event, top_tracks=1)
    assert report["secondary_photons_by_pdg"] == {211: 1}
    assert report["secondary_tracks_ranked"] == [
        dict(track_id=2, pdg=211, parent_pdg=211, photons=1, illuminated_pmts=1)
    ]
    assert maps["secondary_track_2_pi_plus"] == {1842: 1}
