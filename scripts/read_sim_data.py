"""Read only the WCSim hit arrays needed by the caller.

The historical loader eagerly decompressed sixteen arrays, including large
photon-truth payloads, even though production fitting uses only digitized PMT
IDs, charges, and times. ``fields=None`` preserves the old public helper
contract; the production driver requests its three fit arrays explicitly.
WCSim input may be either the historical NPZ format or a native WCSim ROOT
file.  ROOT entries are decoded one at a time by WatChMaL DataTools' WCSimFile
reader, then adapted to the same three-array event schema used by the fitter.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import os
import sys

import numpy as np


FIT_FIELDS = (
    "digi_hit_pmt",
    "digi_hit_charge",
    "digi_hit_time",
)

TRUTH_TRACK_ID_FIELDS = (
    "track_id",
    "track_pid",
    "track_parent",
)

LEGACY_FIELDS = (
    "true_hit_pmt",
    "true_hit_time",
    "digi_hit_pmt",
    "digi_hit_time",
    "track_start_position",
    "track_stop_position",
    "track_id",
    "track_pid",
    "track_start_time",
    "track_parent",
    "digi_hit_charge",
    "position",
    "direction",
    "energy",
    "track_energy",
    "track_boundary_kes",
)


def read_sim_data(
    file_path: str | Path,
    *,
    fields: Iterable[str] | None = None,
    start_index: int = 0,
    max_events: int | None = None,
) -> dict[str, np.ndarray]:
    """Load selected WCSim hit arrays from NPZ or native ROOT input.

    For ROOT files, set ``DATATOOLS`` to the WatChMaL DataTools checkout and
    use its normal PyROOT/WCSim runtime.  Only the requested event window is
    materialized, avoiding the full-file memory cost of an NPZ conversion.
    """
    requested = tuple(LEGACY_FIELDS if fields is None else fields)
    if not requested:
        raise ValueError("at least one WCSim NPZ field must be requested")
    if len(set(requested)) != len(requested):
        raise ValueError("WCSim NPZ field requests must not contain duplicates")

    path = Path(file_path).expanduser()
    if start_index < 0:
        raise ValueError("start_index must be nonnegative")
    if max_events is not None and max_events < 0:
        raise ValueError("max_events must be nonnegative or None")

    if path.suffix.lower() == ".root":
        unsupported = set(requested) - set(FIT_FIELDS)
        if unsupported:
            raise ValueError(
                "Native WCSim ROOT currently provides digitized-hit fields "
                f"only; unsupported requested fields: {sorted(unsupported)}"
            )
        return _read_wcsim_root(path, requested, start_index, max_events)

    with np.load(path, allow_pickle=True) as archive:
        missing = [name for name in requested if name not in archive.files]
        if missing:
            raise KeyError(
                f"WCSim NPZ {path} is missing required arrays: {missing}"
            )
        stop = None if max_events is None else start_index + max_events
        return {name: archive[name][start_index:stop] for name in requested}


def import_wcsim_file():
    """Locate the DataTools native ROOT reader without requiring it for NPZ."""
    datatools = os.environ.get("DATATOOLS", "").strip()
    if datatools:
        datatools_path = Path(datatools).expanduser().resolve()
        if (datatools_path / "root_utils").is_dir() and str(datatools_path) not in sys.path:
            sys.path.insert(0, str(datatools_path))
    try:
        from root_utils.root_file_utils import WCSimFile
    except ImportError as exc:
        raise RuntimeError(
            "Reading native WCSim ROOT requires WatChMaL DataTools and its "
            "PyROOT/WCSim runtime. Set DATATOOLS to the DataTools checkout "
            "and source the WCSim environment before running LicketyFit."
        ) from exc
    return WCSimFile


def _read_wcsim_root(
    path: Path,
    requested: tuple[str, ...],
    start_index: int,
    max_events: int | None,
) -> dict[str, np.ndarray]:
    """Read a bounded event window using WatChMaL DataTools' WCSimFile."""
    reader = import_wcsim_file()(str(path))
    try:
        total = int(reader.nevent)
        stop = total if max_events is None else min(total, start_index + max_events)
        first = min(start_index, total)
        count = stop - first
        print(
            f"Reading WCSim ROOT entries {first:,}–{stop:,} of {total:,} "
            f"from {path}...",
            flush=True,
        )
        columns: dict[str, list[np.ndarray]] = {name: [] for name in requested}
        progress_step = max(1, count // 10)
        for entry in range(first, stop):
            reader.get_event(entry)
            digits = reader.get_digitized_hits()
            values = {
                "digi_hit_pmt": digits["pmt"],
                "digi_hit_charge": digits["charge"],
                "digi_hit_time": digits["time"],
            }
            lengths = {name: np.asarray(values[name]).size for name in requested}
            if len(set(lengths.values())) > 1:
                raise ValueError(
                    f"WCSim ROOT entry {entry} has inconsistent hit-array "
                    f"lengths: {lengths}"
                )
            for name in requested:
                columns[name].append(np.asarray(values[name]))
            completed = entry - first + 1
            if completed == count or completed % progress_step == 0:
                print(
                    f"  decoded {completed:,}/{count:,} requested WCSim events",
                    flush=True,
                )
    finally:
        root_file = getattr(reader, "file", None)
        if root_file is not None and root_file.IsOpen():
            root_file.Close()

    return {
        name: np.asarray(events, dtype=object)
        for name, events in columns.items()
    }
