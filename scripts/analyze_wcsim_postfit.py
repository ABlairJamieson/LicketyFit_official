#!/usr/bin/env python3
"""Apply topology-study event cuts to existing LicketyFit results, without refitting."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import pickle


def input_key(value):
    """Treat CERNBox's home and user EOS aliases as the same path."""
    path = Path(value).resolve()
    parts = path.parts
    if len(parts) > 4 and parts[1] == "eos" and parts[2].startswith("home-"):
        return Path("/eos/user", parts[2][5:], *parts[3:])
    return path


def join_results(fits, topology, charge_max=1500., min_prompt_pmts=1):
    source = fits.get("metadata", {}).get("input_file")
    if not source:
        raise ValueError("Fit output has no metadata.input_file; cannot verify the source")
    source_key = input_key(source)
    path_cache = {}
    matched = {}
    for row in topology:
        path = row["input_file"]
        if path not in path_cache:
            path_cache[path] = input_key(path)
        if path_cache[path] != source_key:
            continue
        index = int(row["event_index"])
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
                           "initial_kinetic_energy_mev") if k in fits]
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
        output.append(dict(row, fit_accepted=bool(accepted[i]), pass_charge=pass_charge,
                           pass_prompt=pass_prompt, selected=pass_prompt and bool(accepted[i]),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path, help="Trusted LicketyFit .dict pickle from your run")
    parser.add_argument("topology", type=Path, help="event_topology.csv for the same original input")
    parser.add_argument("--charge-max", type=float, default=1500.)
    parser.add_argument("--min-prompt-pmts", type=int, default=1)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.charge_max) or args.charge_max <= 0 or args.min_prompt_pmts < 1:
        parser.error("charge-max and min-prompt-pmts must be positive")
    with args.fits.open("rb") as handle:
        fits = pickle.load(handle)
    with args.topology.open(newline="", encoding="utf-8") as handle:
        rows = join_results(fits, csv.DictReader(handle), args.charge_max, args.min_prompt_pmts)
    counts = Counter(scanned=len(rows))
    for key in ("fit_accepted", "pass_charge", "pass_prompt", "selected"):
        counts[key] = sum(row[key] for row in rows)
    summary = dict(counts, charge_max_exclusive=args.charge_max, min_prompt_pmts=args.min_prompt_pmts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "postfit_events.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(rows, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
