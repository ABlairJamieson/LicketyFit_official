#!/usr/bin/env python3
"""Inspect primary pion truth and map all-time detected photons from a DataTools NPZ."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TRACK_FIELDS = ("track_id", "track_pid", "track_parent", "track_flag")
PHOTON_FIELDS = ("true_hit_pmt", "true_hit_parent")


def unit(vector):
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        return None
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else None


def inspect_event(event):
    """Resolve the primary by track record, never by pion PDG alone."""
    report = {}
    event_dir = unit(event.get("direction"))
    if event_dir is not None:
        report["event_direction"] = event_dir.tolist()
    tracks = {}
    primary = None
    if all(k in event for k in TRACK_FIELDS):
        ids, pids, parents, flags = [np.asarray(event[k], dtype=int).reshape(-1) for k in TRACK_FIELDS]
        if len({len(ids), len(pids), len(parents), len(flags)}) != 1:
            raise ValueError("Inconsistent track column lengths")
        multiplicity = Counter(ids)
        tracks = {int(i): (int(p), int(f)) for i, p, f in zip(ids, parents, flags)
                  if multiplicity[i] == 1}
        candidates = np.flatnonzero((np.abs(pids) == 211) & (parents == 0) & (flags == 0))
        report["primary_candidates"] = [int(i) for i in ids[candidates]]
        if len(candidates) == 1 and multiplicity[ids[candidates[0]]] == 1:
            index = candidates[0]
            primary = int(ids[index])
            report["primary_track_id"] = primary
            report["primary_track_pid"] = int(pids[index])
            if "pid" in event:
                report["event_pid"] = int(event["pid"])
                report["pid_agrees"] = report["event_pid"] == report["primary_track_pid"]
            direction = unit(event["track_dir"][index]) if "track_dir" in event else None
            if direction is not None:
                report["track_direction"] = direction.tolist()
                if event_dir is not None:
                    report["direction_difference_deg"] = float(
                        np.degrees(np.arccos(np.clip(event_dir @ direction, -1., 1.))))
            if {"track_start_position", "track_stop_position"} <= event.keys():
                start = np.asarray(event["track_start_position"][index], dtype=float)
                stop = np.asarray(event["track_stop_position"][index], dtype=float)
                if start.shape == stop.shape == (3,) and np.isfinite([start, stop]).all():
                    report["track_start_cm"] = start.tolist()
                    report["track_stop_cm"] = stop.tolist()
                    report["start_to_stop_cm"] = float(np.linalg.norm(stop - start))
                    chord = unit(stop - start)
                    if chord is not None and direction is not None:
                        report["track_direction_to_chord_deg"] = float(
                            np.degrees(np.arccos(np.clip(direction @ chord, -1., 1.))))
    if primary is None:
        report["primary_status"] = "Missing track fields or no unique primary charged pion"
    elif "track_direction" not in report:
        report["primary_status"] = "Primary identified; stored track direction unavailable"

    maps = {}
    if all(k in event for k in PHOTON_FIELDS):
        pmts, parent_ids = [np.asarray(event[k], dtype=int).reshape(-1) for k in PHOTON_FIELDS]
        if len(pmts) != len(parent_ids):
            raise ValueError("Photon PMT and parent arrays have different lengths")
        for label in ("primary_pion", "secondaries", "unclassified"):
            maps[label] = Counter()
        for pmt, parent in zip(pmts, parent_ids):
            track = tracks.get(int(parent))
            if parent <= 0 or primary is None:
                label = "unclassified"
            elif parent == primary:
                label = "primary_pion"
            elif track is not None and track[0] != 0 and track[1] == 0:
                label = "secondaries"
            else:
                label = "unclassified"
            maps[label][int(pmt)] += 1
        report["photon_counts_all_times"] = {k: sum(v.values()) for k, v in maps.items()}
    else:
        report["photon_status"] = "Missing " + ", ".join(k for k in PHOTON_FIELDS if k not in event)
    return report, maps


def render(entry, maps, out, mapping_path, offset, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.plot_event import load_wcsim_to_wcte_mapping, plot_event

    mapping = load_wcsim_to_wcte_mapping(mapping_path)
    displayable = {key: {pmt: n for pmt, n in counts.items()
                         if (tube := mapping.get(pmt + offset)) is not None
                         and 0 <= tube // 100 < 106 and tube % 100 < 19}
                   for key, counts in maps.items()}
    report["photon_counts_outside_display"] = {
        key: sum(counts.values()) - sum(displayable[key].values()) for key, counts in maps.items()
    }
    vmax = max((n for counts in displayable.values() for n in counts.values()), default=1)
    for label, counts in displayable.items():
        if not counts:
            continue
        fig, _ = plot_event(np.array(list(counts.items())), quantity="charge", pmt_id_mode="wcsim",
                            mapping_path=mapping_path, pmt_id_offset=offset, show=False,
                            vmin=0, vmax=vmax, color_label="Detected truth photons / PMT")
        fig.suptitle(f"Original entry {entry} | {label.replace('_', ' ')} | "
                     f"{sum(counts.values()):,} displayed photons (all times)", color="white")
        fig.savefig(out / f"entry_{entry}_{label}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def main():
    from scripts.plot_event import DEFAULT_MAPPING_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Trusted original DataTools NPZ, not a hit skim")
    parser.add_argument("--entries", type=int, nargs="+", default=[411, 569])
    parser.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--npz-tube-offset", type=int, default=1)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    fields = (*TRACK_FIELDS, *PHOTON_FIELDS, "pid", "direction", "track_dir",
              "track_start_position", "track_stop_position")
    events = {entry: {} for entry in args.entries}
    with np.load(args.npz, allow_pickle=True) as archive:
        available = set(archive.files)
        # Decompress one field at a time; retain only the requested entries.
        for key in fields:
            if key not in available:
                continue
            print(f"Reading {key}", flush=True)
            column = archive[key]
            for entry, event in events.items():
                if not 0 <= entry < len(column):
                    parser.error(f"Entry {entry} outside {key} ({len(column)} entries)")
                event[key] = np.array(column[entry], copy=True)
            del column
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"source": str(args.npz), "available_fields": sorted(available),
              "entries": {}}
    for entry, event in events.items():
        result, maps = inspect_event(event)
        render(entry, maps, args.output_dir, args.mapping_file, args.npz_tube_offset, result)
        report["entries"][entry] = result
    rendered = json.dumps(report, indent=2)
    (args.output_dir / "photon_truth_summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
