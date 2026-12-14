from scripts.compare_wcsim_prompt_fits import compare


def test_match_original_ids_and_exclude_unpaired_fits(tmp_path):
    row = dict(input_file=str(tmp_path / "original.npz"), event_index="8",
               pass_cuts="True", fit_accepted="True", truth_direction_z="-.5",
               truth_vertex_z_cm="-100", fit_cz=".5", fit_z="-1400")
    second = dict(row, event_index="9")
    tight = dict(row, fit_cz="-.4", fit_z="-1100")
    rows, summary = compare([row, second], [dict(second, fit_accepted="False"), tight])
    assert [r["event_index"] for r in rows] == [8, 9]
    assert summary["accepted_both_on_common_cuts"] == 1
    assert summary["backward_truth"] == {"n": 1, "fitted_forward_50ns": 1, "fitted_forward_20ns": 0}
    assert summary["z_mm"]["median_paired_change_abs_error"] == -300
