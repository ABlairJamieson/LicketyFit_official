#!/usr/bin/env python3
"""Count pion light sources and lepton companions in an original DataTools NPZ."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

MASS = {211: 139.57039, 11: 0.51099895}
FIELDS = ("track_id", "track_pid", "track_parent", "track_flag", "track_energy",
          "true_hit_parent", "true_hit_pmt")


def lepton_source(pid, parent):
    """Parent types are hints, not process labels or ancestry links."""
    if parent == 999 or parent == 0:
        return "unknown_parent"
    if (pid, parent) in {(11, 13), (-11, -13)}:
        return "muon_parent_decay_compatible"
    if abs(parent) == 13:
        return "other_muon_parent"
    if parent == 22:
        return "gamma_parent"
    if abs(parent) == 211:
        return "charged_pion_parent"
    if abs(parent) == 11:
        return "electron_or_positron_parent"
    if abs(parent) == 111:
        return "neutral_pion_parent"
    return f"other_parent_{parent}"


def event_metrics(event, n=1.333, min_photons=10, min_pmts=5):
    ids, pids, parents, flags, energy, emitter, pmts = [
        np.asarray(event[key]).reshape(-1) for key in FIELDS
    ]
    if len({len(ids), len(pids), len(parents), len(flags), len(energy)}) != 1 or len(emitter) != len(pmts):
        raise ValueError("Truth arrays have inconsistent lengths")
    multiplicity = Counter(ids)
    tracks = {int(i): (int(pid), int(parent), float(e)) for i, pid, parent, flag, e
              in zip(ids, pids, parents, flags, energy)
              if i > 0 and flag == 0 and multiplicity[i] == 1}
    photons = Counter(int(i) for i in emitter)
    illuminated = {}
    for i, pmt in zip(emitter, pmts):
        if i in tracks and pmt >= 0:
            illuminated.setdefault(int(i), set()).add(int(pmt))
    gamma_threshold = 1 / math.sqrt(1 - n**-2)
    pions, leptons = [], []
    pion_above, pion_visible = 0, 0
    sources, source_photons = Counter(), Counter()
    row = dict(photons=len(emitter), unclassified_photons=len(emitter),
               above_threshold_electrons=0, above_threshold_positrons=0,
               light_emitting_electrons=0, light_emitting_positrons=0,
               pion_tracks_unknown_energy=0)
    for i, (pid, parent, e) in tracks.items():
        count = photons[i]
        if pid != 0:
            row["unclassified_photons"] -= count
        if abs(pid) not in MASS:
            continue
        above = math.isfinite(e) and e > MASS[abs(pid)] * gamma_threshold
        if abs(pid) == 211:
            if not math.isfinite(e) or e < MASS[211] - 0.001:
                row["pion_tracks_unknown_energy"] += 1
            pion_above += above
            pion_visible += above and count >= min_photons and len(illuminated.get(i, ())) >= min_pmts
            pions.append((count, i, parent))
        else:
            species = "electrons" if pid == 11 else "positrons"
            row[f"above_threshold_{species}"] += above
            row[f"light_emitting_{species}"] += count > 0
            leptons.append(count)
            if count:
                label = lepton_source(pid, parent)
                sources[label] += 1
                source_photons[label] += count
    leading, leading_id, parent = max(pions, default=(0, None, None))
    primary = [count for count, _, p in pions if p == 0]
    total = len(emitter)
    row.update(pion_above_threshold=pion_above, pion_light_candidates=pion_visible,
               pion_light_emitting=sum(count > 0 for count, _, _ in pions),
               pion_photons=sum(p[0] for p in pions), lepton_photons=sum(leptons),
               leading_pion_track_id=leading_id, leading_pion_photons=leading,
               leading_pion_fraction=leading / total if total else None,
               single_pion_majority=2 * leading > total,
               primary_pion_majority=len(primary) == 1 and 2 * primary[0] > total,
               secondary_pion_majority=2 * leading > total and parent != 0,
               pion_and_lepton_light=any(p[0] for p in pions) and any(leptons),
               above_threshold_pion_and_lepton=pion_above > 0 and (
                   row["above_threshold_electrons"] + row["above_threshold_positrons"] > 0))
    return row, sources, source_photons


def summarize(rows):
    n = len(rows)
    def histogram(key):
        return dict(sorted(Counter(row[key] for row in rows).items()))
    rates = {}
    for key in ("single_pion_majority", "primary_pion_majority", "secondary_pion_majority",
                "pion_and_lepton_light", "above_threshold_pion_and_lepton"):
        count = sum(row[key] for row in rows)
        rates[key] = dict(count=count, fraction=count / n if n else None)
    with_light = sum(r["photons"] > 0 for r in rows)
    return dict(events=n, events_with_detected_photons=with_light,
                multiplicity_above_threshold=histogram("pion_above_threshold"),
                multiplicity_light_candidates=histogram("pion_light_candidates"),
                multiplicity_light_emitting=histogram("pion_light_emitting"),
                events_with_unclassified_photons=sum(r["unclassified_photons"] > 0 for r in rows),
                unclassified_photons=sum(r["unclassified_photons"] for r in rows),
                total_detected_photons=sum(r["photons"] for r in rows),
                events_with_unknown_pion_energy=sum(r["pion_tracks_unknown_energy"] > 0 for r in rows),
                rates=rates,
                single_pion_majority_fraction_among_events_with_light=(
                    rates["single_pion_majority"]["count"] / with_light if with_light else None))


def prompt_event(event, start, width, offset):
    """Apply the digit window to truth arrival times under a stated clock offset."""
    relative = np.asarray(event["true_hit_time"], dtype=float).reshape(-1) + offset - start
    if len(relative) != len(event["true_hit_parent"]) or len(relative) != len(event["true_hit_pmt"]):
        raise ValueError("Truth time, parent and PMT arrays have different lengths")
    finite = np.isfinite(relative)
    keep = finite & (relative >= 0) & (relative < width)
    counts = dict(before=int(np.sum(finite & (relative < 0))), inside=int(keep.sum()),
                  after=int(np.sum(finite & (relative >= width))), nonfinite=int((~finite).sum()))
    return dict(event, **{k: np.asarray(event[k])[keep] for k in ("true_hit_parent", "true_hit_pmt")}), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Trusted original NPZ (not a skim)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--index-of-refraction", type=float, default=1.333)
    parser.add_argument("--min-photons", type=int, default=10, help="Minimum photons per light candidate")
    parser.add_argument("--min-pmts", type=int, default=5, help="Minimum distinct PMTs per light candidate")
    parser.add_argument("--max-events", type=int, help="Optional limit for a pilot")
    parser.add_argument("--prompt-csv", type=Path, help="Matching topology CSV with recorded digit window starts")
    parser.add_argument("--truth-time-offset-ns", type=float,
                        help="Add to truth arrival times to put them on the analysis digit clock")
    args = parser.parse_args()
    n = args.index_of_refraction
    if not math.isfinite(n) or n <= 1 or min(args.min_photons, args.min_pmts) < 1 or (
        args.max_events is not None and args.max_events < 1
    ):
        parser.error("Require finite refractive index > 1 and positive counts")
    windows = {}
    if args.prompt_csv:
        if args.truth_time_offset_ns is None or not math.isfinite(args.truth_time_offset_ns):
            parser.error("--prompt-csv requires explicit --truth-time-offset-ns (0 tests a shared clock)")
        width = float(json.loads(args.prompt_csv.with_name("summary.json").read_text(
            encoding="utf-8"))["prompt_window_ns"])
        if not math.isfinite(width) or width <= 0:
            parser.error("Invalid prompt width in topology summary")
        with args.prompt_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if Path(row["input_file"]).resolve() != args.npz.resolve() or row["status"] != "prompt":
                    continue
                entry, start = int(row["event_index"]), float(row["prompt_start_ns"])
                if entry in windows or not math.isfinite(start):
                    parser.error(f"Duplicate or invalid prompt start at entry {entry}")
                windows[entry] = start
        if not windows:
            parser.error("No prompt rows match the original NPZ path")
    fields = (*FIELDS, "true_hit_time") if args.prompt_csv else FIELDS
    with np.load(args.npz, allow_pickle=True) as archive:
        missing = sorted(set(fields) - set(archive.files))
        if missing:
            parser.error(f"Missing original truth columns: {', '.join(missing)}")
        columns = {}
        for key in fields:
            print(f"Reading {key}", flush=True)
            column = archive[key]
            columns[key] = column[:args.max_events].copy() if args.max_events else column
            del column
    lengths = {len(value) for value in columns.values()}
    if len(lengths) != 1:
        parser.error("NPZ truth columns have different event counts")
    rows = []
    prompt_rows, matched_all_rows = [], []
    prompt_counts, prompt_tracks, prompt_photons, prompt_sources = (Counter() for _ in range(4))
    matched_tracks, matched_photons, matched_sources = (Counter() for _ in range(3))
    source_tracks, source_photons, source_events = Counter(), Counter(), Counter()
    for entry in range(lengths.pop()):
        try:
            event = {key: col[entry] for key, col in columns.items()}
            row, tracks, photons = event_metrics(event, n, args.min_photons, args.min_pmts)
            if entry in windows:
                gated, counts = prompt_event(event, windows[entry], width, args.truth_time_offset_ns)
                pr, pt, pp = event_metrics(gated, n, args.min_photons, args.min_pmts)
                prompt_rows.append(dict(event_index=entry, **pr))
                matched_all_rows.append(row)
                matched_tracks.update(tracks)
                matched_photons.update(photons)
                matched_sources.update(tracks.keys())
                prompt_counts.update(counts)
                prompt_tracks.update(pt)
                prompt_photons.update(pp)
                prompt_sources.update(pt.keys())
        except ValueError as exc:
            raise ValueError(f"Original entry {entry}: {exc}") from exc
        rows.append(dict(event_index=entry, **row))
        source_tracks.update(tracks)
        source_photons.update(photons)
        source_events.update(tracks.keys())
        if (entry + 1) % 1000 == 0:
            print(f"Analyzed {entry + 1:,} entries", flush=True)
    if not rows:
        parser.error("NPZ has no events")
    report = dict(source=str(args.npz), refractive_index=n,
                  charged_pion_threshold_ke_mev=MASS[211] * (1 / math.sqrt(1 - n**-2) - 1),
                  min_candidate_photons=args.min_photons, min_candidate_pmts=args.min_pmts,
                  **summarize(rows))
    report["lepton_parent_categories"] = {
        key: dict(events=source_events[key], tracks=source_tracks[key], photons=source_photons[key])
        for key in sorted(source_tracks)
    }
    if args.prompt_csv:
        if not prompt_rows:
            parser.error("No prompt rows overlap the analyzed entries")
        report["prompt_comparison"] = dict(
            window_ns=width, truth_time_offset_ns=args.truth_time_offset_ns,
            timing_counts=dict(prompt_counts), all_times_same_events=summarize(matched_all_rows),
            prompt=summarize(prompt_rows),
            all_times_lepton_parent_categories={
                k: dict(events=matched_sources[k], tracks=matched_tracks[k], photons=matched_photons[k])
                for k in sorted(matched_tracks)
            },
            prompt_lepton_parent_categories={
                k: dict(events=prompt_sources[k], tracks=prompt_tracks[k], photons=prompt_photons[k])
                for k in sorted(prompt_tracks)
            },
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "pion_light_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if prompt_rows:
        with (args.output_dir / "pion_light_prompt_events.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(prompt_rows[0]))
            writer.writeheader()
            writer.writerows(prompt_rows)
    rendered = json.dumps(report, indent=2)
    (args.output_dir / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
