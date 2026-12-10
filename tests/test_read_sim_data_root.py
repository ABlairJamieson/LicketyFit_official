import sys
import types

import numpy as np

from scripts.read_sim_data import read_sim_data


def test_native_wcsim_root_reads_only_requested_event_window(monkeypatch, tmp_path):
    calls = []

    class FakeWCSimFile:
        nevent = 5

        def __init__(self, path):
            calls.append(("open", path))

        def get_event(self, entry):
            calls.append(("event", entry))
            self.entry = entry

        def get_digitized_hits(self):
            return {
                "pmt": np.asarray([self.entry]),
                "charge": np.asarray([self.entry + 0.5]),
                "time": np.asarray([self.entry + 1.0]),
            }

    root_utils = types.ModuleType("root_utils")
    root_utils.__path__ = []
    root_file_utils = types.ModuleType("root_utils.root_file_utils")
    root_file_utils.WCSimFile = FakeWCSimFile
    monkeypatch.setitem(sys.modules, "root_utils", root_utils)
    monkeypatch.setitem(sys.modules, "root_utils.root_file_utils", root_file_utils)

    source = tmp_path / "sample.root"
    result = read_sim_data(
        source,
        fields=("digi_hit_pmt", "digi_hit_charge", "digi_hit_time"),
        start_index=2,
        max_events=2,
    )

    assert [call[1] for call in calls if call[0] == "event"] == [2, 3]
    np.testing.assert_array_equal(result["digi_hit_pmt"][:, 0], [2, 3])
    np.testing.assert_array_equal(result["digi_hit_charge"][:, 0], [2.5, 3.5])
    np.testing.assert_array_equal(result["digi_hit_time"][:, 0], [3.0, 4.0])


def test_npz_event_window_is_zero_based_and_bounded(tmp_path):
    source = tmp_path / "sample.npz"
    np.savez(
        source,
        digi_hit_pmt=np.asarray([[10], [11], [12], [13]], dtype=object),
        digi_hit_charge=np.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=object),
        digi_hit_time=np.asarray([[5.0], [6.0], [7.0], [8.0]], dtype=object),
    )

    result = read_sim_data(
        source,
        fields=("digi_hit_pmt", "digi_hit_charge", "digi_hit_time"),
        start_index=1,
        max_events=2,
    )
    np.testing.assert_array_equal(result["digi_hit_pmt"][:, 0], [11, 12])
    np.testing.assert_array_equal(result["digi_hit_time"][:, 0], [6.0, 7.0])
