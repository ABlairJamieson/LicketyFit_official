"""Audit trigger and burst gates on a fixed DataTools pion pilot; no fitting."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def audit(event, burst_start, trigger, skim=None):
    dt, charge, ids, index = (np.asarray(event[key]).reshape(-1) for key in
                              ("digi_hit_time", "digi_hit_charge", "digi_hit_pmt", "digi_hit_trigger"))
    offsets = np.asarray(event["trigger_time"], dtype=float).reshape(-1)
    if len({len(dt), len(charge), len(ids), len(index)}) != 1 or not 0 <= trigger < len(offsets):
        raise ValueError("Missing trigger or misaligned digits")
    if np.any((index < 0) | (index >= len(offsets))) or not np.isfinite(offsets[trigger]):
        raise ValueError("Invalid trigger metadata")
    times = dt + offsets[index.astype(int)]
    good = np.isfinite(charge) & (charge > 0)
    ph_time = np.asarray(event["true_hit_time"]).reshape(-1)
    ph_parent = np.asarray(event["true_hit_parent"]).reshape(-1)
    primary = np.asarray(event["track_id"]).reshape(-1)[
        (np.asarray(event["track_pid"]).reshape(-1) == 211)
        & (np.asarray(event["track_flag"]).reshape(-1) == 0)
        & (np.asarray(event["track_parent"]).reshape(-1) == 0)]
    if len(primary) != 1 or primary[0] <= 0:
        raise ValueError("No unique physical primary pi+ track")
    result = dict(trigger_time_ns=float(offsets[trigger]),
                  burst_minus_trigger_ns=float(burst_start - offsets[trigger]))
    for name, start, association in (("trigger", offsets[trigger], index == trigger),
                                     ("burst", burst_start, True)):
        digit_gate = good & association & (times >= start) & (times < start + 20)
        if skim is not None:
            skim[name].append((ids[digit_gate], charge[digit_gate], times[digit_gate] - start))
        photon_gate = (ph_time >= start) & (ph_time < start + 20)
        total = int(photon_gate.sum())
        fraction = float(np.count_nonzero(photon_gate & (ph_parent == primary[0])) / total) if total else None
        result.update({f"{name}_pmts": int(np.unique(ids[digit_gate]).size),
                       f"{name}_photons": total, f"{name}_primary_fraction": fraction})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Trusted original DataTools NPZ")
    parser.add_argument("topology", type=Path, help="Saved burst-relative 50-event list")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trigger", type=int, default=0)
    parser.add_argument("--export-skims", type=Path, help="New directory for digit-only NPZs and entry map")
    args = parser.parse_args()
    with args.topology.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    entries = [int(row["event_index"]) for row in manifest]
    if len(entries) != 50 or len(set(entries)) != 50:
        parser.error("Expected 50 distinct original entries")
    if {Path(row["input_file"]).name for row in manifest} != {args.npz.name}:
        parser.error("The manifest and NPZ must refer to the same simulation file")
    fields = ("digi_hit_time", "digi_hit_charge", "digi_hit_pmt", "digi_hit_trigger", "trigger_time",
              "true_hit_time", "true_hit_parent", "track_id", "track_pid", "track_flag", "track_parent")
    with np.load(args.npz, allow_pickle=True) as source:
        selected = {key: source[key][entries] for key in fields}
    rows = []
    skims = {"trigger": [], "burst": []} if args.export_skims else None
    for i, (entry, row) in enumerate(zip(entries, manifest, strict=True)):
        try:
            values = audit({key: selected[key][i] for key in fields}, float(row["prompt_start_ns"]),
                           args.trigger, skims)
        except ValueError as exc:
            raise ValueError(f"Original entry {entry}: {exc}") from exc
        rows.append(dict(original_entry=entry, saved_burst_pmts=int(row["prompt_pmts"]), **values))
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if skims is not None:
        args.export_skims.mkdir(parents=True, exist_ok=False)
        for name, events in skims.items():
            columns = {}
            for key, values in zip(("digi_hit_pmt", "digi_hit_charge", "digi_hit_time"), zip(*events)):
                column = np.empty(len(events), dtype=object)
                column[:] = list(values)
                columns[key] = column
            np.savez_compressed(args.export_skims / f"{name}_20ns.npz", **columns)
        (args.export_skims / "original_entries.json").write_text(json.dumps(entries), encoding="utf-8")
    print(json.dumps({
        "events": len(rows), "trigger_index": args.trigger,
        "burst_pmt_counts_reproduced": sum(r["burst_pmts"] == r["saved_burst_pmts"] for r in rows),
        **{name: {
            "empty": sum(r[f"{name}_pmts"] == 0 for r in rows),
            "fewer_than_10_pmts": sum(r[f"{name}_pmts"] < 10 for r in rows),
            "median_pmts": float(np.median([r[f"{name}_pmts"] for r in rows])),
            "primary_photon_majority": sum((r[f"{name}_primary_fraction"] or 0) > 0.5 for r in rows),
        } for name in ("burst", "trigger")},
    }, indent=2))


if __name__ == "__main__":
    main()
