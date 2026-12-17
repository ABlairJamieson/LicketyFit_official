#!/usr/bin/env python3
"""Inspect primary pion truth and map all-time detected photons from a DataTools NPZ."""

import argparse
from collections import Counter
import csv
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


PARTICLES = {11: "electron", -11: "positron", 13: "mu_minus", -13: "mu_plus",
             211: "pi_plus", -211: "pi_minus", 22: "gamma", 2212: "proton"}


def inspect_event(event, top_tracks=0, photon_labels=None):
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
        tracks = {int(i): (int(p), int(f), int(pid)) for i, p, f, pid in zip(ids, parents, flags, pids)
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
        by_pid, by_track = {}, {}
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
            if photon_labels is not None:
                timing_label = label
                if label == "secondaries" and (track[2], track[0]) in {(11, 13), (-11, -13)}:
                    timing_label = "muon_decay_compatible"
                photon_labels.append(timing_label)
            if label == "secondaries":
                by_pid.setdefault(track[2], Counter())[int(pmt)] += 1
                by_track.setdefault(int(parent), Counter())[int(pmt)] += 1
        report["photon_counts_all_times"] = {k: sum(v.values()) for k, v in maps.items()}
        report["secondary_photons_by_pdg"] = {
            pid: sum(counts.values()) for pid, counts in sorted(by_pid.items())
        }
        ranked = sorted(by_track, key=lambda i: (-sum(by_track[i].values()), i))
        report["secondary_tracks_ranked"] = [
            dict(track_id=i, pdg=tracks[i][2], parent_pdg=tracks[i][0],
                 photons=sum(by_track[i].values()), illuminated_pmts=len(by_track[i]))
            for i in ranked
        ]
        if top_tracks:
            for i in ranked[:top_tracks]:
                pid = tracks[i][2]
                name = PARTICLES.get(pid, f"pdg_{pid}")
                maps[f"secondary_track_{i}_{name}"] = by_track[i]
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


def timing_diagnostic(event, labels, start, width, mode, offset, trigger_index=None):
    from LicketyFit.TimeClustering import event_hit_times

    times, _ = event_hit_times(event, "trigger-plus" if mode == "trigger_plus" else "raw")
    digits = np.asarray(event["digi_hit_pmt"]).reshape(-1)
    charge = np.asarray(event["digi_hit_charge"]).reshape(-1)
    photon_pmts = np.asarray(event["true_hit_pmt"]).reshape(-1)
    photon_times = np.asarray(event["true_hit_time"], dtype=float).reshape(-1) + offset
    if len(photon_times) != len(photon_pmts):
        raise ValueError("Truth time and PMT arrays are not aligned")
    good = np.isfinite(times) & np.isfinite(charge) & (charge > 0)
    relative = times - start
    prompt = good & (relative >= 0) & (relative < width)
    if trigger_index is not None:
        prompt &= np.asarray(event["digi_hit_trigger"]).reshape(-1) == trigger_index
    # Compare the earliest digit in the selected burst to the nearest truth
    # photon on that PMT, without requiring truth to be in the window.
    first, truth = {}, {}
    for pmt, t in zip(digits[prompt], times[prompt]):
        first[pmt] = min(t, first.get(pmt, np.inf))
    for pmt, t in zip(photon_pmts, photon_times):
        if pmt in first and np.isfinite(t):
            truth.setdefault(pmt, []).append(t)
    residual = np.array([first[pmt] - min(values, key=lambda t: abs(t - first[pmt]))
                         for pmt, values in truth.items()])
    summary = dict(prompt_digit_pmts=len(first), with_truth_on_same_pmt=len(residual),
                   matched_within_3_ns=int(np.count_nonzero(np.abs(residual) <= 3)),
                   median_digit_minus_nearest_truth_ns=float(np.median(residual)) if residual.size else None,
                   median_abs_nearest_residual_ns=float(np.median(np.abs(residual))) if residual.size else None)
    groups = {name: photon_times[np.asarray(labels, dtype=str) == name] - start for name in
              ("primary_pion", "muon_decay_compatible", "secondaries", "unclassified")}
    summary["truth_photons_in_window"] = {
        key: int(np.count_nonzero((value >= 0) & (value < width))) for key, value in groups.items()}
    return summary, residual, groups


def plot_timing(entry, diagnostic, width, out, anchor="burst"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary, residual, groups = diagnostic
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    reference = "trigger" if anchor == "trigger" else "digit burst"
    fig.suptitle(f"Original entry {entry}: photon truth relative to the {reference}")
    for ax, limits in zip(axes, [(-25, 100), (-100, 10000)]):
        bins = np.linspace(*limits, 126)
        for name, values in groups.items():
            h = np.histogram(values, bins)[0]
            if h.any():
                ax.stairs(h, bins, label=name.replace("_", " "))
        ax.axvspan(0, width, alpha=.15, label="Digit prompt window")
        ax.set(xlabel=f"Arrival time relative to {reference} (ns)", ylabel="Photons / bin", yscale="log")
        ax.legend(fontsize=7)
    ax = axes[2]
    if residual.size:
        ax.hist(residual, bins=40, histtype="step")
    ax.axvline(0, color="k", ls="--")
    ax.set(xlabel="First prompt digit − nearest truth photon on same PMT (ns)",
           ylabel="PMTs / bin",
           title=f"{summary['matched_within_3_ns']}/{summary['prompt_digit_pmts']} within 3 ns")
    fig.savefig(out / f"entry_{entry}_photon_timing.png", dpi=150)
    plt.close(fig)


def composite_sources(event, keep, rank):
    """Rank emitting tracks and retain unknown ancestry in PMT voting."""
    mass = {11: .510999, 13: 105.6584, 211: 139.57039,
            321: 493.677, 2212: 938.272, 1000010020: 1875.613}
    ids = np.asarray(event["track_id"], dtype=int)
    repeats = Counter(ids)
    tracks = {}
    for j, track in enumerate(ids):
        if track <= 0 or repeats[track] != 1 or event["track_flag"][j] != 0 or event["track_pid"][j] == 0:
            continue
        pid = int(event["track_pid"][j])
        m = mass.get(abs(pid))
        ke = float(event["track_energy"][j]) - m if m is not None and "track_energy" in event else np.nan
        tracks[int(track)] = (j, pid, m, ke)
    votes = {}
    totals = Counter()
    for pmt, parent in zip(event["true_hit_pmt"][keep], event["true_hit_parent"][keep]):
        source = int(parent) if parent in tracks else None
        votes.setdefault(int(pmt), Counter())[source] += 1
        if source is not None:
            totals[source] += 1
    def order(track):
        ke = tracks[track][3]
        return (-ke if rank == "energy" and np.isfinite(ke) else
                np.inf if rank == "energy" else -totals[track], -totals[track], track)
    return tracks, votes, totals, sorted(totals, key=order)[:5]


def render_composite(entry, event, out, mapping_path, offset, window, rank, anchor="burst"):
    import matplotlib.pyplot as plt
    from scripts.plot_event import _event_display, load_wcsim_to_wcte_mapping, plot_event
    from scripts.display_pion_skim import cone_rays, project_cone
    from LicketyFit.TimeClustering import event_hit_times

    keep = np.ones(len(event["true_hit_pmt"]), dtype=bool)
    gate_label = "all times"
    if window is not None:
        start, width, shift, clock = window
        dt = np.asarray(event["true_hit_time"], dtype=float) + shift - start
        keep = (dt >= 0) & (dt < width)
        gate_label = (f"first {width:g} ns after trigger" if anchor == "trigger"
                      else f"first {width:g} ns of recorded burst")
    tracks, votes, totals, ranked = composite_sources(event, keep, rank)
    colors = dict(zip(ranked, ("cyan", "#ff8050", "#65ee60", "#f77bff", "#ffff60")))
    mapping = load_wcsim_to_wcte_mapping(mapping_path)
    hits = [(p, sum(count.values())) for p, count in votes.items()
            if (channel := mapping.get(p + offset)) is not None
            and 0 <= channel // 100 < 106 and channel % 100 < 19]
    if not hits:
        print(f"Entry {entry}: no mapped photons for composite ({gate_label})")
        return
    fig, ax = plot_event(np.array(hits), quantity="charge", pmt_id_mode="wcsim",
                        mapping_path=mapping_path, pmt_id_offset=offset, show=False,
                        color_label="Detected truth photons / PMT")
    display = _event_display()
    coords = display.coordinates_eachChannel()
    charged = None
    if {"digi_hit_charge", "digi_hit_pmt"} <= event.keys():
        charge = np.asarray(event["digi_hit_charge"], dtype=float)
        digit_keep = np.isfinite(charge) & (charge > 0)
        if window is not None:
            times, _ = event_hit_times(event, "trigger-plus" if clock == "trigger_plus" else "raw")
            dt = times - start
            digit_keep &= (dt >= 0) & (dt < width)
        charged = set(np.asarray(event["digi_hit_pmt"])[digit_keep])
    outlines = {}
    for pmt in sorted(votes if charged is None else charged):
        channel = mapping.get(pmt + offset)
        if channel is None or not (0 <= channel // 100 < len(coords) // 19 and channel % 100 < 19):
            continue
        count = votes.get(pmt, {})
        maximum = max(count.values(), default=0)
        leaders = [track for track, value in count.items() if value == maximum]
        winner = leaders[0] if len(leaders) == 1 else None
        outlines.setdefault(colors.get(winner, ".65"), []).append(coords[19 * (channel // 100) + channel % 100])
    for color, xy in outlines.items():
        ax.scatter(*np.asarray(xy).T, s=19, facecolors="none", edgecolors=color,
                   linewidths=.65, zorder=4)
    for track in ranked:
        j, pid, mass, ke = tracks[track]
        color = colors[track]
        cone = None
        if mass is not None and {"track_dir", "track_start_position"} <= event.keys():
            cone = cone_rays(event["track_dir"][j], ke, 1.333, mass_mev=mass)
        segments = []
        if cone is not None:
            vertex = np.asarray(event["track_start_position"][j], dtype=float)
            if vertex.shape == (3,) and np.isfinite(vertex).all():
                segments = project_cone(vertex, cone[1], mapping_path, display.mPMT_2D_projection)
        for segment in segments:
            ax.plot(*segment.T, color=color, lw=.65, alpha=.8)
        name = PARTICLES.get(pid, f"PDG {pid}").replace("_", " ")
        energy = f", KE {ke:.1f} MeV" if np.isfinite(ke) else ""
        ax.plot([], [], color=color, marker="o", markerfacecolor="none", lw=.65,
                label=f"{name} #{track}: {totals[track]} photons{energy}" + ("" if segments else " (no cone)"))
    ax.plot([], [], color=".65", marker="o", markerfacecolor="none", ls="none",
            label="Other, unknown, tied, or no truth photons")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), fontsize=7, ncol=2,
              facecolor="black", labelcolor="white")
    fig.suptitle(f"Original entry {entry} | {gate_label} | tracks ranked by {rank}\n"
                 "Circles: most truth photons, not digit charge; lines: initial cones", color="white")
    fig.savefig(out / f"entry_{entry}_photon_composite.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    from scripts.plot_event import DEFAULT_MAPPING_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Trusted original DataTools NPZ, not a hit skim")
    parser.add_argument("--entries", type=int, nargs="+", default=[411, 569])
    parser.add_argument("--top-tracks", type=int, default=0,
                        help="Also draw this many brightest secondary tracks per event")
    parser.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--npz-tube-offset", type=int, default=1)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--composite", action="store_true")
    parser.add_argument("--rank-tracks", choices=("photons", "energy"), default="photons")
    parser.add_argument("--prompt-csv", type=Path, help="Matching topology CSV for timing diagnostics")
    parser.add_argument("--truth-time-offset-ns", type=float, default=0.)
    args = parser.parse_args()
    if args.top_tracks < 0:
        parser.error("--top-tracks must be nonnegative")
    fields = (*TRACK_FIELDS, *PHOTON_FIELDS, "pid", "direction", "track_dir",
              "track_start_position", "track_stop_position")
    if args.composite:
        fields += ("track_energy", "digi_hit_pmt", "digi_hit_charge")
    windows = {}
    if args.prompt_csv:
        if not np.isfinite(args.truth_time_offset_ns):
            parser.error("Truth time offset must be finite")
        width = float(json.loads(args.prompt_csv.with_name("summary.json").read_text(
            encoding="utf-8"))["prompt_window_ns"])
        with args.prompt_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                entry = int(row["event_index"])
                if (entry in args.entries and Path(row["input_file"]).resolve() == args.npz.resolve()
                        and (row["status"] == "prompt" or row.get("prompt_anchor") == "trigger")):
                    if entry in windows:
                        parser.error(f"Duplicate prompt row for entry {entry}")
                    windows[entry] = row
        if set(args.entries) != windows.keys() or not np.isfinite(width) or width <= 0:
            parser.error("Need matching prompt rows and a valid window width for all requested entries")
        timing_fields = ("true_hit_time", "digi_hit_time", "digi_hit_charge", "digi_hit_pmt",
                         "digi_hit_trigger", "trigger_time")
        fields = tuple(dict.fromkeys((*fields, *timing_fields)))
    events = {entry: {} for entry in args.entries}
    with np.load(args.npz, allow_pickle=True) as archive:
        available = set(archive.files)
        if args.prompt_csv and (missing := (set(timing_fields[:4]) | set(PHOTON_FIELDS)) - available):
            parser.error(f"Missing timing fields: {', '.join(sorted(missing))}")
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
        labels = [] if args.prompt_csv else None
        result, maps = inspect_event(event, top_tracks=args.top_tracks, photon_labels=labels)
        render(entry, maps, args.output_dir, args.mapping_file, args.npz_tube_offset, result)
        if args.composite:
            if set((*TRACK_FIELDS, *PHOTON_FIELDS)) <= event.keys():
                window = ((float(windows[entry]["prompt_start_ns"]), width, args.truth_time_offset_ns,
                           windows[entry]["time_mode"])
                          if args.prompt_csv else None)
                render_composite(entry, event, args.output_dir, args.mapping_file,
                                 args.npz_tube_offset, window, args.rank_tracks,
                                 windows[entry].get("prompt_anchor", "burst") if args.prompt_csv else "burst")
            else:
                print(f"Entry {entry}: missing track or photon fields for composite")
        if args.prompt_csv:
            row = windows[entry]
            diagnostic = timing_diagnostic(event, labels, float(row["prompt_start_ns"]),
                                           width, row["time_mode"], args.truth_time_offset_ns,
                                           int(row["prompt_trigger_index"]) if row.get("prompt_anchor") == "trigger" else None)
            result["timing"] = dict(diagnostic[0], window_ns=width,
                                    truth_time_offset_ns=args.truth_time_offset_ns)
            plot_timing(entry, diagnostic, width, args.output_dir, row.get("prompt_anchor", "burst"))
        report["entries"][entry] = result
    rendered = json.dumps(report, indent=2)
    (args.output_dir / "photon_truth_summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
