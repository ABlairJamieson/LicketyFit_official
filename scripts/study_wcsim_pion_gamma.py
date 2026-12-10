#!/usr/bin/env python3
"""Compare prompt PMT topology in WCSim pi+, pi-, and gamma samples."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from LicketyFit.TimeClustering import event_hit_times
from LicketyFit.TruthTopology import infer_tagged_gamma_topology
from scripts.read_sim_data import FIT_FIELDS, import_wcsim_file

METRICS = {
    "prompt_charge": "Prompt charge (digitized WCSim units)",
    "prompt_pmts": "Distinct prompt PMTs",
    "mean_hit_z": "Mean hit-ray z component",
    "mean_direction_z": "Mean direction cos(angle to +z)",
    "forward_hit_fraction": "Fraction of PMT rays pointing downstream",
    "ring_axis_z": "Ring axis cos(angle to +z)",
    "ring_opening_deg": "Ring opening angle (deg)",
    "ring_rms_deg": "RMS scatter about ring (deg)",
    "ring_coverage_deg": "Ring azimuth occupied (360° − largest gap)",
}


def events(path, limit, gamma_truth=False):
    """Yield entry, hit fields, native PMT positions (cm), and optional truth."""
    if path.suffix.lower() == ".root":
        reader = import_wcsim_file()(str(path))
        try:
            for entry in range(min(limit, int(reader.nevent))):
                reader.get_event(entry)
                digits = reader.get_digitized_hits()
                truth = gamma_truth_fields(reader.get_event_info(), reader.get_tracks()) if gamma_truth else {}
                yield entry, {
                    "digi_hit_pmt": digits["pmt"],
                    "digi_hit_charge": digits["charge"],
                    "digi_hit_time": digits["time"],
                    "digi_hit_trigger": digits["trigger"],
                    "trigger_time": reader.get_triggers()["time"],
                }, np.asarray(digits["position"], dtype=float).reshape(-1, 3), truth
        finally:
            if reader.file.IsOpen():
                reader.file.Close()
    else:
        with np.load(path, allow_pickle=True) as archive:
            # NPZ decompresses each column on access. Load each just once.
            keys = (*FIT_FIELDS, "digi_hit_trigger", "trigger_time")
            cols = {key: archive[key] for key in keys if key in FIT_FIELDS or key in archive.files}
        for entry in range(min(limit, len(cols["digi_hit_pmt"]))):
            yield entry, {key: value[entry] for key, value in cols.items()}, None, {}


def gamma_truth_fields(info, tracks):
    """Reuse the conservative track labels and record an EM start-depth proxy."""
    truth = infer_tagged_gamma_topology({
        "pid": [info["pid"]], "energy": [info["energy"]],
        "track_id": [tracks["id"]], "track_pid": [tracks["pid"]],
        "track_parent": [tracks["parent"]], "track_energy": [tracks["energy"]],
    }, 0)
    times = np.asarray(tracks["start_time"], dtype=float)
    z = np.asarray(tracks["start_position"], dtype=float).reshape(-1, 3)[:, 2]
    em = np.flatnonzero((np.abs(tracks["pid"]) == 11) & np.isfinite(times) & np.isfinite(z))
    return {
        "production_class": truth["production_class"],
        "primary_energy_mev": float(info["energy"]),
        "first_electron_start_z_cm": float(z[em[np.argmin(times[em])]]) if em.size else None,
    }


def cone_metrics(rays):
    """Fit a small circle on the unit sphere by orthogonal plane regression.

    A cone at a fixed vertex satisfies axis·ray = cos(opening angle).
    The least-variance direction is the plane normal. Report scatter in
    angle, not in cosine, so narrow and wide rings can be compared.
    """
    if len(rays) < 4:
        return {}
    mean = rays.mean(axis=0)
    centered = rays - mean
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(rays))
    if eigenvalues[1] <= 1e-10 or eigenvalues[1] - eigenvalues[0] <= 1e-10:
        return {}
    axis = axes[:, 0]
    if axis @ mean < 0:
        axis = -axis
    opening = np.degrees(np.arccos(np.clip(axis @ mean, -1, 1)))
    angles = np.degrees(np.arccos(np.clip(rays @ axis, -1, 1)))
    # A short arc can fit tightly even when the event does not look like a ring.
    basis = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, basis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    azimuth = np.sort(np.arctan2(rays @ v, rays @ u))
    gap = np.max(np.diff(np.r_[azimuth, azimuth[0] + 2 * np.pi]))
    return {
        "ring_axis_x": float(axis[0]), "ring_axis_y": float(axis[1]),
        "ring_axis_z": float(axis[2]), "ring_opening_deg": float(opening),
        "ring_rms_deg": float(np.sqrt(np.mean((angles - opening) ** 2))),
        "ring_coverage_deg": float(360 - np.degrees(gap)),
    }


def measure(event, xyz, geometry, vertex, charge_max, prompt_ns, time_mode):
    """Apply the inclusive-event charge prefilter, then measure prompt hits."""
    ids = np.asarray(event["digi_hit_pmt"], dtype=int).reshape(-1)
    charge = np.asarray(event["digi_hit_charge"], dtype=float).reshape(-1)
    if len(ids) != len(charge):
        raise ValueError("digit PMT and charge arrays have different lengths")
    good_charge = np.isfinite(charge) & (charge > 0)
    total = float(np.sum(charge[good_charge]))
    row = {"total_charge": total, "status": "fails_charge", "prompt_pmts": 0}
    if total >= charge_max:
        return row
    times, clock = event_hit_times(event, time_mode)
    if len(times) != len(ids):
        raise ValueError("digit time and PMT arrays have different lengths")
    valid = good_charge & np.isfinite(times)
    row.update(status="no_prompt_hits", time_mode=clock, prompt_charge=0.0, prompt_digits=0)
    if not valid.any():
        return row
    eligible = np.flatnonzero(valid)
    start = float(times[eligible].min())
    keep = eligible[times[eligible] - start < prompt_ns]
    # Repeated digits contribute charge but not extra direction/ring weight.
    _, first = np.unique(ids[keep], return_index=True)
    chosen = keep[first]
    if xyz is None:
        try:
            xyz = np.asarray([geometry[int(ids[i])] for i in chosen])
        except KeyError as exc:
            raise ValueError(f"PMT {exc.args[0]} missing from NPZ geometry; check PMT IDs and geofile") from exc
    else:
        xyz = xyz[chosen]
    rays = xyz - vertex
    norm = np.linalg.norm(rays, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("invalid PMT position or PMT coincides with the assumed vertex")
    rays /= norm[:, None]
    mean = rays.mean(axis=0)
    resultant = np.linalg.norm(mean)
    row.update(
        status="prompt", prompt_start_ns=start, prompt_charge=float(charge[keep].sum()),
        prompt_digits=len(keep), prompt_pmts=len(chosen),
        mean_hit_z=float(mean[2]), mean_resultant=float(resultant),
        mean_direction_z=float(mean[2] / resultant) if resultant > 1e-12 else None,
        forward_hit_fraction=float(np.mean(rays[:, 2] > 0)),
        **cone_metrics(rays),
    )
    return row


def plot_results(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted({row["group"] for row in rows if row["status"] == "prompt"})
    for page, offset in enumerate(range(0, len(METRICS), 4), 1):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        for ax, (key, label) in zip(axes.flat, list(METRICS.items())[offset:offset + 4]):
            values = {
                group: [r[key] for r in rows if r["group"] == group
                        and r["status"] == "prompt" and r.get(key) is not None]
                for group in groups
            }
            pooled = [v for seq in values.values() for v in seq]
            if pooled:
                bins = np.histogram_bin_edges(pooled, bins=40)
                for group, seq in values.items():
                    if seq:
                        ax.hist(seq, bins=bins, density=True, histtype="step",
                                label=f"{group} (n={len(seq):,})")
                ax.legend(fontsize=8)
            ax.set(xlabel=label, ylabel="Unit-area density")
        for ax in list(axes.flat)[len(METRICS) - offset:]:
            ax.set_visible(False)
        fig.savefig(output / f"topology_{page}.png", dpi=150)
        plt.close(fig)

    labels = dict(METRICS, first_electron_start_z_cm="First e± track start z (WCSim cm)")
    pairs_to_plot = [("ring_opening_deg", "ring_rms_deg"),
                     ("mean_direction_z", "ring_opening_deg")]
    if any(r.get("first_electron_start_z_cm") is not None for r in rows):
        pairs_to_plot.extend([("first_electron_start_z_cm", "ring_opening_deg"),
                              ("first_electron_start_z_cm", "prompt_charge")])
    fig, axes = plt.subplots(len(pairs_to_plot) // 2, 2,
                             figsize=(11, 2.25 * len(pairs_to_plot)), layout="constrained")
    for ax, (x, y) in zip(axes.flat, pairs_to_plot):
        for group in groups:
            pairs = [(r[x], r[y]) for r in rows if r["group"] == group
                     and r.get(x) is not None and r.get(y) is not None]
            if pairs:
                ax.scatter(*np.asarray(pairs).T, s=8, alpha=0.3, label=group)
        ax.set(xlabel=labels[x], ylabel=labels[y])
        if ax.collections:
            ax.legend(fontsize=8)
    fig.savefig(output / "ring_correlations.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pi-plus", "pi-minus", "gamma"):
        parser.add_argument(f"--{flag}", type=Path, default=[], nargs="+")
    parser.add_argument("--vertex-cm", type=float, nargs=3, required=True,
                        metavar=("X", "Y", "Z"), help="Common nominal vertex in WCSim coordinates")
    parser.add_argument("--charge-max", type=float, default=1500)
    parser.add_argument("--prompt-ns", type=float, default=50)
    parser.add_argument("--time-mode", choices=("auto", "raw", "trigger-plus"), default="auto")
    parser.add_argument("--max-events-per-file", type=int, default=1000)
    parser.add_argument("--geofile", type=Path, help="WCSim mapping geofile for NPZ input only")
    parser.add_argument("--npz-tube-offset", type=int, default=1,
                        help="Add to NPZ PMT IDs to obtain the geofile tube numbers")
    parser.add_argument("--gamma-truth-csv", type=Path,
                        help="Optional existing topology CSV keyed by input_file and event_index")
    parser.add_argument("--gamma-root-truth", action="store_true",
                        help="Split native ROOT gamma events by charged-pion truth signature")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (not np.isfinite([*args.vertex_cm, args.charge_max, args.prompt_ns]).all()
            or min(args.charge_max, args.prompt_ns, args.max_events_per_file) <= 0):
        parser.error("vertex must be finite and charge, time and event limits must be positive")
    samples = {"pi+": args.pi_plus, "pi-": args.pi_minus, "gamma": args.gamma}
    if not any(samples.values()):
        parser.error("supply at least one sample with --pi-plus, --pi-minus, or --gamma")
    if (args.gamma_root_truth or args.gamma_truth_csv) and not args.gamma:
        parser.error("gamma truth options require --gamma input")
    if args.gamma_root_truth and (args.gamma_truth_csv or any(p.suffix.lower() != ".root" for p in args.gamma)):
        parser.error("--gamma-root-truth requires ROOT gamma input and no truth CSV")
    geometry = None
    if any(p.suffix.lower() == ".npz" for files in samples.values() for p in files):
        if args.geofile is None:
            parser.error("--geofile is required for NPZ input")
        table = np.loadtxt(args.geofile, skiprows=5, usecols=(0, 3, 4, 5), ndmin=2)
        geometry = {int(row[0]) - args.npz_tube_offset: row[1:] for row in table}
    truth = {}
    if args.gamma_truth_csv:
        with args.gamma_truth_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (Path(row["input_file"]).resolve(), int(row["event_index"]))
                truth[key] = row["production_class"]
    rows = []
    cutflow = {}
    for sample, paths in samples.items():
        for path in paths:
            if path.suffix.lower() not in {".root", ".npz"}:
                parser.error(f"Expected a ROOT or NPZ file: {path}")
            print(f"{sample}: reading {path}", flush=True)
            resolved = path.resolve()
            use_root_truth = sample == "gamma" and args.gamma_root_truth
            for entry, event, xyz, event_truth in events(path, args.max_events_per_file, use_root_truth):
                group = sample
                if sample == "gamma" and args.gamma_truth_csv:
                    group = "gamma: " + truth.get((resolved, entry), "unmatched")
                if use_root_truth:
                    group = "gamma: " + event_truth["production_class"]
                try:
                    row = measure(event, xyz, geometry, np.asarray(args.vertex_cm),
                                  args.charge_max, args.prompt_ns, args.time_mode)
                except ValueError as exc:
                    raise ValueError(f"{path}, entry {entry}: {exc}") from exc
                rows.append(dict(sample=sample, group=group, input_file=str(resolved),
                                 event_index=entry, **event_truth, **row))
                counts = cutflow.setdefault(group, Counter())
                counts["scanned"] += 1
                counts["passes_charge"] += row["status"] != "fails_charge"
                counts["has_prompt_hits"] += row["status"] == "prompt"
                counts["has_ring_fit"] += "ring_rms_deg" in row
                if (entry + 1) % 250 == 0:
                    print(f"  scanned {entry + 1:,} entries", flush=True)
    if not rows:
        raise SystemExit("No events read")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output_dir / "event_topology.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"vertex_wcsim_cm": args.vertex_cm, "charge_max_exclusive": args.charge_max,
               "prompt_window_ns": args.prompt_ns, "time_mode_requested": args.time_mode,
               "time_modes_used": Counter(r["time_mode"] for r in rows if "time_mode" in r),
               "cutflow": cutflow}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(rows, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
