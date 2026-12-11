#!/usr/bin/env python3
"""Apply topology-study event cuts to existing LicketyFit results, without refitting."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from LicketyFit.TimeClustering import event_hit_times


def input_key(value):
    """Treat CERNBox's home and user EOS aliases as the same path."""
    path = Path(value).resolve()
    parts = path.parts
    if len(parts) > 4 and parts[1] == "eos" and parts[2].startswith("home-"):
        return Path("/eos/user", parts[2][5:], *parts[3:])
    return path


def join_results(fits, topology, charge_max=1500., min_prompt_pmts=1, pion_ke_min=None,
                 skim_sample=None):
    source = fits.get("metadata", {}).get("input_file")
    if not source:
        raise ValueError("Fit output has no metadata.input_file; cannot verify the source")
    source_key = input_key(source)
    path_cache = {}
    matched = {}
    for row in topology:
        path = row["input_file"]
        if skim_sample is None:
            if path not in path_cache:
                path_cache[path] = input_key(path)
            if path_cache[path] != source_key:
                continue
            index = int(row["event_index"])
        else:
            if row.get("sample") != skim_sample or row.get("licketyfit_event_index") in (None, ""):
                continue
            index = int(row["licketyfit_event_index"])
        if index in matched:
            raise ValueError(f"Duplicate topology row for entry {index}")
        matched[index] = row
    indices = fits.get("source_event_index")
    accepted = fits.get("fit_accepted", fits.get("minimum_found"))
    if indices is None or accepted is None:
        raise ValueError("Expected source_event_index and fit_accepted or minimum_found")
    if len(indices) != len(accepted) or len(set(indices)) != len(indices):
        raise ValueError("Fit entry indices are duplicated or not aligned with fit status")
    if not len(indices):
        raise ValueError("No fit entries found")
    missing = set(indices) - matched.keys()
    if missing:
        raise ValueError(f"Missing topology rows for {len(missing)} fit entries from {source}; "
                         f"first missing entry: {min(missing)}")
    columns = [k for k in ("x", "y", "z", "cx", "cy", "cz", "length",
                           "initial_kinetic_energy_mev", "range_equivalent_ke_mev") if k in fits]
    if any(len(fits[k]) != len(indices) for k in columns):
        raise ValueError("A fit result column is not aligned with source_event_index")
    output = []
    for i, index in enumerate(indices):
        row = matched[index]
        # Above the topology prefilter, prompt multiplicity wasn't evaluated.
        charge = float(row["total_charge"])
        pass_charge = charge < charge_max
        prompt_count = row.get("prompt_pmts")
        if pass_charge and row["status"] == "fails_charge":
            raise ValueError("Requested charge cut is looser than the topology CSV; regenerate it")
        pass_prompt = pass_charge and bool(prompt_count) and int(prompt_count) >= min_prompt_pmts
        energy = row.get("pion_kinetic_energy_mev")
        pid = row.get("primary_pid")
        pass_truth = pion_ke_min is None or (
            pid not in (None, "") and abs(int(pid)) == 211
            and energy not in (None, "") and math.isfinite(float(energy))
            and float(energy) > pion_ke_min
        )
        pass_cuts = pass_prompt and pass_truth
        output.append(dict(row, fit_accepted=bool(accepted[i]), pass_charge=pass_charge,
                           fit_input_event_index=index,
                           pass_prompt=pass_prompt, pass_truth=pass_truth,
                           pass_cuts=pass_cuts, selected=pass_cuts and bool(accepted[i]),
                           **{f"fit_{key}": fits[key][i] for key in columns}))
    return output


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, y, title in zip(axes, ("fit_cz", "fit_z"), ("Direction", "Vertex z")):
        x = "truth_direction_z" if y == "fit_cz" else "truth_vertex_z_cm"
        scale = 1 if y == "fit_cz" else 10  # WCSim truth cm; fitter mm.
        for label, subset in [("All accepted fits", [r for r in rows if r["fit_accepted"]]),
                              ("Accepted + event cuts", [r for r in rows if r["selected"]])]:
            pairs = [(float(r[x]) * scale, float(r[y])) for r in subset
                     if r.get(x) not in (None, "") and r.get(y) not in (None, "")
                     and math.isfinite(float(r[x])) and math.isfinite(float(r[y]))]
            if pairs:
                ax.scatter(*zip(*pairs), s=10, alpha=.4, label=f"{label} (n={len(pairs)})")
        unit = "" if scale == 1 else " (mm)"
        ax.set(title=title, xlabel=f"Truth {title.lower()}{unit}",
               ylabel=f"Fit {title.lower()}{unit}")
        if ax.collections:
            lo, hi = ax.get_xlim()
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, "No paired truth and fit values", transform=ax.transAxes, ha="center")
    fig.savefig(out / "postfit_truth.png", dpi=150)
    plt.close(fig)


def truth_pairs(rows, x, y, x_scale=1.):
    pairs = [(float(row[x]) * x_scale, float(row[y])) for row in rows
             if row.get(x) not in (None, "") and row.get(y) not in (None, "")]
    points = np.asarray(pairs, dtype=float).reshape(-1, 2)
    return points[np.isfinite(points).all(axis=1)]


def plot_selected_truth(rows, out, charge_max, width_ns, min_prompt_pmts, pion_ke_min=None):
    import matplotlib.pyplot as plt

    passed = [r for r in rows if r["pass_cuts"]]
    selected = [r for r in passed if r["fit_accepted"]]
    cuts = f"Total charge < {charge_max:g}; at least {min_prompt_pmts} PMT(s) in {width_ns:g} ns"
    if pion_ke_min is not None:
        cuts += f"; true charged-pion KE > {pion_ke_min:g} MeV"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(f"Existing accepted fits after event cuts (n={len(selected):,})\n{cuts}")
    for ax, x, y, label, scale in [
        (axes[0], "truth_direction_z", "fit_cz", "direction cos(angle to +z)", 1.),
        (axes[1], "truth_vertex_z_cm", "fit_z", "vertex z (mm)", 10.),
    ]:
        points = truth_pairs(selected, x, y, scale)
        if points.size:
            ax.scatter(*points.T, s=9, alpha=.45)
            if y == "fit_cz":
                ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
            # Draw in data coordinates so differing axis scales do not distort
            # the meaning of the reference line.
            lo, hi = ax.get_xlim()
            (ref,) = ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ref.set_label("Fit = truth")
            ax.set_xlim(lo, hi)
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, "No paired values", transform=ax.transAxes, ha="center")
        ax.set(xlabel=f"True {label}", ylabel=f"Fitted {label}",
               title=f"{len(points):,} paired events")
    fig.savefig(out / "postfit_truth_selected.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    fig.suptitle(f"Prompt hits in cut events (n={len(passed):,}; no fit-quality cut)\n{cuts}")
    for ax, key, label in zip(axes, ("prompt_pmts", "prompt_digits", "prompt_charge"),
                             ("Distinct prompt PMTs", "Prompt digits", "Prompt digitized charge")):
        points = truth_pairs(passed, "pion_kinetic_energy_mev", key)
        if points.size:
            ax.scatter(*points.T, s=9, alpha=.45)
        else:
            ax.text(.5, .5, "No paired pion truth values", transform=ax.transAxes, ha="center")
        ax.set(xlabel="True primary pion kinetic energy (MeV)", ylabel=label,
               title=f"{len(points):,} paired events")
    fig.savefig(out / "postfit_prompt_vs_truth_energy.png", dpi=150)
    plt.close(fig)


def timing_histograms(rows, source, width_ns):
    """Reapply the recorded window to original digits, not to fit observables."""
    edges = np.linspace(-200., width_ns + 200., 91)
    counts = np.zeros((2, len(edges) - 1), dtype=int)
    outside = 0
    if len({input_key(r["input_file"]) for r in rows}) != 1:
        raise ValueError("Timing replay needs a single original NPZ")
    with np.load(source, allow_pickle=True) as archive:
        keys = ("digi_hit_time", "digi_hit_charge", "digi_hit_pmt",
                "digi_hit_trigger", "trigger_time")
        columns = {k: archive[k] for k in keys if k in archive.files}
    for row in rows:
        if not row["pass_charge"] or row["status"] != "prompt":
            continue
        index = int(row["event_index"])
        event = {k: col[index] for k, col in columns.items()}
        mode = row["time_mode"]
        if mode not in {"trigger_plus", "raw", "raw_missing_trigger_metadata"}:
            raise ValueError(f"Unknown topology timing convention: {mode}")
        times, _ = event_hit_times(event, "trigger-plus" if mode == "trigger_plus" else "raw")
        q = np.asarray(event["digi_hit_charge"], dtype=float).reshape(-1)
        ids = np.asarray(event["digi_hit_pmt"]).reshape(-1)
        valid = np.isfinite(q) & (q > 0) & np.isfinite(times)
        relative = times[valid] - float(row["prompt_start_ns"])
        keep = (relative >= 0) & (relative < width_ns)
        if (keep.sum() != int(row["prompt_digits"])
                or np.unique(ids[valid][keep]).size != int(row["prompt_pmts"])
                or not np.isclose(q[valid][keep].sum(), float(row["prompt_charge"]))):
            raise ValueError(f"Prompt window does not reproduce topology CSV at entry {index}")
        counts[0] += np.histogram(relative, bins=edges)[0]
        outside += np.count_nonzero((relative < edges[0]) | (relative > edges[-1]))
        if row["pass_cuts"]:
            counts[1] += np.histogram(relative[keep], bins=edges)[0]
    return edges, counts, int(outside)


def plot_hits(rows, out, charge_max, width_ns, timing=None):
    import matplotlib.pyplot as plt

    selected = [r for r in rows if r["pass_charge"]]
    prompt = [r for r in rows if r["pass_cuts"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, raw, cut, xlabel in [
        (axes[0, 0], "total_pmts", "prompt_pmts", "Distinct PMTs per event"),
        (axes[0, 1], "total_digits", "prompt_digits", "Digits per event"),
        (axes[1, 0], "total_charge", "prompt_charge", "Digitized charge per event"),
    ]:
        all_values = [float(r[raw]) for r in rows]
        edges = np.histogram_bin_edges([0.] + all_values
                                      + ([charge_max] if raw == "total_charge" else []), bins=60)
        for label, subset, key in [
            ("All matched events: all hits", rows, raw),
            ("Charge < cut: all hits", selected, raw),
            ("All requested cuts: prompt hits only", prompt, cut),
        ]:
            if subset:
                ax.hist([float(r[key]) for r in subset], bins=edges, histtype="step",
                        label=f"{label} (n={len(subset):,})")
        if raw == "total_charge":
            ax.axvline(charge_max, color="k", ls="--", label=f"Total charge cut: {charge_max:g}")
        ax.set(xlabel=xlabel, ylabel="Events / bin", yscale="log")
        ax.legend(fontsize=8)

    ax = axes[1, 1]
    if timing is not None:
        edges, counts, outside = timing
        ax.stairs(counts[0], edges, label="Charge selected: all timed hits")
        ax.stairs(counts[1], edges, label="All requested cuts: prompt hits only")
        ax.axvspan(0, width_ns, alpha=.15, label=f"{width_ns:g} ns window")
        ax.set(xlabel="Time relative to recorded prompt start (ns)", ylabel="Digits / bin",
               title=f"{outside:,} all-time digits outside view")
    else:
        ax.hist([float(r["prompt_start_ns"]) for r in prompt], bins=50, histtype="step",
                label="Selected event window starts")
        ax.set(xlabel="Prompt window start on analysis clock (ns)", ylabel="Events / bin",
               title="NPZ required for hit-time distribution")
    if (timing is None and not prompt) or (timing is not None and not counts.any()):
        ax.text(.5, .5, "No hits to plot", transform=ax.transAxes, ha="center")
    else:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.savefig(out / "postfit_hit_cuts.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path, help="Trusted LicketyFit .dict pickle from your run")
    parser.add_argument("topology", type=Path, help="event_topology.csv for the same original input")
    parser.add_argument("--charge-max", type=float, default=1500.)
    parser.add_argument("--min-prompt-pmts", type=int, default=1)
    parser.add_argument("--pion-ke-min", type=float,
                        help="Require true primary charged-pion kinetic energy strictly above this value (MeV)")
    parser.add_argument("--input-npz", type=Path, help="Local copy of the original NPZ if moved")
    parser.add_argument("--skim-sample", choices=("pi+", "pi-", "gamma"),
                        help="Join fits of the adjacent exported skim using licketyfit_event_index")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.charge_max) or args.charge_max <= 0 or args.min_prompt_pmts < 1:
        parser.error("charge-max and min-prompt-pmts must be positive")
    if args.pion_ke_min is not None and (not math.isfinite(args.pion_ke_min) or args.pion_ke_min < 0):
        parser.error("pion-ke-min must be finite and nonnegative")
    with args.fits.open("rb") as handle:
        fits = pickle.load(handle)
    if args.skim_sample is not None:
        label = {"pi+": "pi_plus", "pi-": "pi_minus", "gamma": "gamma"}[args.skim_sample]
        expected = args.topology.with_name(f"licketyfit_{label}.npz")
        actual = fits.get("metadata", {}).get("input_file")
        if not actual or input_key(actual) != input_key(expected):
            parser.error(f"Fit input must be the skim adjacent to the topology CSV: {expected}")
    with args.topology.open(newline="", encoding="utf-8") as handle:
        topology = csv.DictReader(handle)
        if args.pion_ke_min is not None and not {"primary_pid", "pion_kinetic_energy_mev"}.issubset(
            topology.fieldnames or ()
        ):
            parser.error("pion energy cut requires primary_pid and pion_kinetic_energy_mev in the topology CSV")
        rows = join_results(fits, topology, args.charge_max, args.min_prompt_pmts,
                            args.pion_ke_min, skim_sample=args.skim_sample)
    topology_summary = args.topology.with_name("summary.json")
    width_ns = 50.
    if topology_summary.is_file():
        width_ns = float(json.loads(topology_summary.read_text(encoding="utf-8"))["prompt_window_ns"])
    if not math.isfinite(width_ns) or width_ns <= 0:
        raise ValueError("Invalid prompt width in the topology summary")
    source = args.input_npz or Path(rows[0]["input_file"])
    single_source = len({input_key(r["input_file"]) for r in rows}) == 1
    timing = (timing_histograms(rows, source, width_ns)
              if single_source and source.suffix.lower() == ".npz" and source.is_file() else None)
    if args.input_npz and timing is None:
        parser.error("--input-npz must point to the original NPZ")
    counts = Counter(scanned=len(rows))
    for key in ("fit_accepted", "pass_charge", "pass_prompt", "pass_cuts", "selected"):
        counts[key] = sum(row[key] for row in rows)
    summary = dict(counts, charge_max_exclusive=args.charge_max, min_prompt_pmts=args.min_prompt_pmts,
                   prompt_window_ns=width_ns, hit_timing_available=timing is not None,
                   pion_ke_min_exclusive_mev=args.pion_ke_min)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "postfit_events.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(rows, args.output_dir)
    plot_selected_truth(rows, args.output_dir, args.charge_max, width_ns, args.min_prompt_pmts,
                        args.pion_ke_min)
    plot_hits(rows, args.output_dir, args.charge_max, width_ns, timing)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
