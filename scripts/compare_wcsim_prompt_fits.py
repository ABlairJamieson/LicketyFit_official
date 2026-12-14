#!/usr/bin/env python3
"""Compare 50 ns and 20 ns fits on matched original WCSim events."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .analyze_wcsim_postfit import input_key
else:
    from analyze_wcsim_postfit import input_key


def indexed(rows):
    files, events = {}, {}
    for row in rows:
        source = row["input_file"]
        if source not in files:
            files[source] = input_key(source)
        key = (files[source], int(row["event_index"]))
        if key in events:
            raise ValueError(f"Duplicate original event: {key}")
        events[key] = row
    return events


def flag(row, key):
    value = row[key].strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"Invalid {key} value: {value!r}")
    return value in {"true", "1"}


METRICS = {
    "cz": ("truth_direction_z", "fit_cz", 1.),
    "z_mm": ("truth_vertex_z_cm", "fit_z", 10.),
}


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else math.nan


def compare(wide_rows, tight_rows):
    wide, tight = indexed(wide_rows), indexed(tight_rows)
    keys = sorted(wide.keys() & tight.keys())
    if not keys:
        raise ValueError("No events match by original input file and entry number")
    summary = dict(matched=len(keys), only_50ns=len(wide)-len(keys), only_20ns=len(tight)-len(keys),
                   pass_cuts_50ns=0, pass_cuts_20ns=0, pass_both_cuts=0,
                   accepted_50ns_on_common_cuts=0, accepted_20ns_on_common_cuts=0,
                   accepted_both_on_common_cuts=0)
    rows = []
    for key in keys:
        a, b = wide[key], tight[key]
        cut_a, cut_b = flag(a, "pass_cuts"), flag(b, "pass_cuts")
        ok_a, ok_b = flag(a, "fit_accepted"), flag(b, "fit_accepted")
        summary["pass_cuts_50ns"] += cut_a
        summary["pass_cuts_20ns"] += cut_b
        summary["pass_both_cuts"] += cut_a and cut_b
        summary["accepted_50ns_on_common_cuts"] += cut_a and cut_b and ok_a
        summary["accepted_20ns_on_common_cuts"] += cut_a and cut_b and ok_b
        paired = cut_a and cut_b and ok_a and ok_b
        summary["accepted_both_on_common_cuts"] += paired
        row = dict(input_file=str(key[0]), event_index=key[1], pass_50ns=cut_a, pass_20ns=cut_b,
                   accepted_50ns=ok_a, accepted_20ns=ok_b, paired=paired)
        for name, (truth_key, fit_key, scale) in METRICS.items():
            truth, check = number(a, truth_key), number(b, truth_key)
            if math.isfinite(truth) and math.isfinite(check) and not math.isclose(truth, check, abs_tol=1e-8):
                raise ValueError(f"Truth mismatch for entry {key}: {truth_key}")
            fa, fb = number(a, fit_key), number(b, fit_key)
            if paired and all(map(math.isfinite, (truth, check, fa, fb))):
                row.update({f"{name}_truth": truth*scale, f"{name}_fit_50ns": fa, f"{name}_fit_20ns": fb,
                            f"{name}_err_50ns": fa-truth*scale, f"{name}_err_20ns": fb-truth*scale})
        rows.append(row)
    for name in METRICS:
        pairs = [(r[f"{name}_err_50ns"], r[f"{name}_err_20ns"]) for r in rows if f"{name}_err_50ns" in r]
        summary[name] = dict(n=len(pairs))
        if pairs:
            a, b = zip(*pairs)
            summary[name].update(median_abs_error_50ns=median(map(abs, a)),
                                 median_abs_error_20ns=median(map(abs, b)),
                                 median_signed_error_50ns=median(a), median_signed_error_20ns=median(b),
                                 median_paired_change_abs_error=median(abs(y)-abs(x) for x, y in pairs),
                                 improved=sum(abs(y) < abs(x) for x, y in pairs),
                                 worsened=sum(abs(y) > abs(x) for x, y in pairs))
    backward = [r for r in rows if r.get("cz_truth", 0.) < 0]
    summary["backward_truth"] = dict(n=len(backward),
        fitted_forward_50ns=sum(r["cz_fit_50ns"] > 0 for r in backward),
        fitted_forward_20ns=sum(r["cz_fit_20ns"] > 0 for r in backward))
    return rows, summary


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, (name, label) in zip(axes, [("cz", "|Fit − truth| in cos(theta to +z)"),
                                       ("z_mm", "|Fit − truth| in vertex z (mm)")]):
        pairs = [(abs(r[f"{name}_err_50ns"]), abs(r[f"{name}_err_20ns"]))
                 for r in rows if f"{name}_err_50ns" in r]
        if pairs:
            ax.scatter(*zip(*pairs), s=10, alpha=.45)
            hi = max(max(x, y) for x, y in pairs) or 1.
            ax.plot([0, hi], [0, hi], "k--", lw=1)
            ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel=f"50 ns: {label}", ylabel=f"20 ns: {label}",
               title=f"{len(pairs)} paired fits; below line = improved")
    fig.savefig(out / "paired_errors.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wide_csv", type=Path, help="50 ns postfit_events.csv")
    parser.add_argument("tight_csv", type=Path, help="20 ns postfit_events.csv")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    with args.wide_csv.open(newline="", encoding="utf-8") as a, args.tight_csv.open(newline="", encoding="utf-8") as b:
        rows, summary = compare(csv.DictReader(a), csv.DictReader(b))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "paired_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    rendered = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    plot(rows, args.output_dir)
    print(rendered)


if __name__ == "__main__":
    main()
