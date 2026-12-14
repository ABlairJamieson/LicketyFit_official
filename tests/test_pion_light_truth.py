from scripts.study_pion_light_truth import event_metrics, prompt_event, summarize


def test_prompt_uses_shifted_arrivals_and_excludes_upper_edge():
    event = dict(true_hit_time=[89, 90, 109, 110, float("nan")],
                 true_hit_parent=[1, 1, 2, 2, 2], true_hit_pmt=[0, 1, 2, 3, 4])
    gated, counts = prompt_event(event, 100, 20, 10)
    assert gated["true_hit_pmt"].tolist() == [1, 2]
    assert counts == dict(before=1, inside=2, after=1, nonfinite=1)


def test_counts_candidates_and_sources_without_reassigning_ambiguous_photons():
    row, tracks, photons = event_metrics(dict(
        track_id=[1, 2, 3, 4, 5, 5], track_pid=[211, -211, -11, 11, 211, 211],
        track_parent=[0, 211, -13, 999, 211, 211], track_flag=[0] * 6,
        track_energy=[230, 220, 20, 20, 250, 250],
        true_hit_parent=[1] * 12 + [2, 2, 3, 4, 5, 99],
        true_hit_pmt=list(range(12)) + [1, 2, 1, 1, 1, 1],
    ))
    assert row["pion_above_threshold"] == 2
    assert row["pion_light_candidates"] == 1
    assert row["single_pion_majority"] and row["primary_pion_majority"]
    assert row["pion_and_lepton_light"] and row["unclassified_photons"] == 2
    assert tracks == photons == {"muon_parent_decay_compatible": 1, "unknown_parent": 1}
    assert summarize([row])["multiplicity_above_threshold"] == {2: 1}


def test_no_light_and_exact_half_are_not_majorities():
    event = dict(track_id=[1], track_pid=[211], track_parent=[0], track_flag=[0],
                 track_energy=[180], true_hit_parent=[1, 99], true_hit_pmt=[0, 0])
    row, _, _ = event_metrics(event)
    assert row["pion_above_threshold"] == 0 and not row["single_pion_majority"]
    row, _, _ = event_metrics(dict(event, true_hit_parent=[], true_hit_pmt=[]))
    assert row["leading_pion_fraction"] is None and not row["single_pion_majority"]
