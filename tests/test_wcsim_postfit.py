import pytest

from scripts.analyze_wcsim_postfit import join_results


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
