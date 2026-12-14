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

from LicketyFit.TimeClustering import _best_window, event_hit_times
from LicketyFit.RingVertex import VERTEX_SEEDS_CM, fit_ring_vertex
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
PION_MASS_MEV = 139.57039
TIMING_EDGES_NS = np.linspace(0, 1000, 201)
CLOCK_EDGES_NS = np.arange(-2000., 10005., 5.)
BURST_EDGES_NS = np.arange(-250., 255., 5.)


def events(path, limit, gamma_truth=False, pion_truth=False, free_vertex=False):
    """Yield entry, hit fields, native PMT positions (cm), and optional truth."""
    if path.suffix.lower() == ".root":
        reader = import_wcsim_file()(str(path))
        try:
            bounds = None
            if free_vertex:
                pmts = np.array([[reader.geo.GetPMT(i).GetPosition(j) for j in range(3)]
                                 for i in range(reader.geo.GetWCNumPMT())])
                bounds = (pmts.min(axis=0), pmts.max(axis=0))
            for entry in range(min(limit, int(reader.nevent))):
                reader.get_event(entry)
                digits = reader.get_digitized_hits()
                truth = {}
                if gamma_truth:
                    truth = gamma_truth_fields(reader.get_event_info(), reader.get_tracks())
                elif pion_truth:
                    info = reader.get_event_info()
                    truth = pion_truth_fields(info["pid"], info["energy"], info.get("direction"), info.get("position"))
                yield entry, {
                    "digi_hit_pmt": digits["pmt"],
                    "digi_hit_charge": digits["charge"],
                    "digi_hit_time": digits["time"],
                    "digi_hit_trigger": digits["trigger"],
                    "trigger_time": reader.get_triggers()["time"],
                    "vertex_bounds": bounds,
                }, np.asarray(digits["position"], dtype=float).reshape(-1, 3), truth
        finally:
            if reader.file.IsOpen():
                reader.file.Close()
    else:
        with np.load(path, allow_pickle=True) as archive:
            # NPZ decompresses each column on access. Load each just once.
            keys = (*FIT_FIELDS, "digi_hit_trigger", "trigger_time")
            if pion_truth and {"pid", "energy"}.issubset(archive.files):
                keys += ("pid", "energy", "direction", "position")
            cols = {key: archive[key] for key in keys if key in FIT_FIELDS or key in archive.files}
        for entry in range(min(limit, len(cols["digi_hit_pmt"]))):
            event = {key: value[entry] for key, value in cols.items()}
            truth = pion_truth_fields(event["pid"], event["energy"], event.get("direction"),
                                      event.get("position")) if "pid" in event else {}
            yield entry, event, None, truth


def pion_truth_fields(pid, energy, direction=None, position=None):
    """DataTools stores primary GetE() (total energy in MeV), not kinetic energy."""
    pid, energy = int(pid), float(energy)
    if abs(pid) != 211 or not np.isfinite(energy) or energy < PION_MASS_MEV - 1e-3:
        return {}
    fields = {"primary_pid": pid, "primary_energy_mev": energy,
              "pion_kinetic_energy_mev": max(0., energy - PION_MASS_MEV)}
    if direction is not None:
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if direction.shape == (3,) and np.isfinite(norm) and norm > 0:
            x, y, z = direction / norm
            fields.update(truth_direction_z=float(z), truth_phi_deg=float(np.degrees(np.arctan2(y, x))))
    if position is not None:
        position = np.asarray(position, dtype=float)
        if position.shape == (3,) and np.isfinite(position).all():
            fields.update({f"truth_vertex_{k}_cm": float(v) for k, v in zip("xyz", position)})
    return fields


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


def measure(event, xyz, geometry, vertex, charge_max, prompt_ns, time_mode, timing=None,
            clock_hist=None, prompt_anchor="densest", vertex_bounds=None, fit_hits=None,
            anchor_search_ns=None):
    """Apply the inclusive-event charge prefilter, then measure prompt hits."""
    ids = np.asarray(event["digi_hit_pmt"], dtype=int).reshape(-1)
    charge = np.asarray(event["digi_hit_charge"], dtype=float).reshape(-1)
    if len(ids) != len(charge):
        raise ValueError("digit PMT and charge arrays have different lengths")
    good_charge = np.isfinite(charge) & (charge > 0)
    total = float(np.sum(charge[good_charge]))
    row = {"total_charge": total, "status": "fails_charge",
           "total_digits": int(good_charge.sum()),
           "total_pmts": int(np.unique(ids[good_charge]).size)}
    if total >= charge_max:
        return row
    times, clock = event_hit_times(event, time_mode)
    if len(times) != len(ids):
        raise ValueError("digit time and PMT arrays have different lengths")
    valid = good_charge & np.isfinite(times)
    row.update(status="no_prompt_hits", time_mode=clock, prompt_charge=0.0,
               prompt_digits=0, prompt_pmts=0, timed_pmts=int(np.unique(ids[valid]).size))
    if not valid.any():
        return row
    eligible = np.flatnonzero(valid)
    first_time = float(times[eligible].min())
    relative_times = times[eligible] - first_time
    search_ns = prompt_ns if anchor_search_ns is None else anchor_search_ns
    burst = _best_window(times[eligible], ids[eligible], charge[eligible],
                         np.nextafter(search_ns, 0))
    start = burst.start_ns if prompt_anchor == "densest" else first_time
    elapsed = times[eligible] - start
    keep = eligible[(elapsed >= 0) & (elapsed < prompt_ns)]
    if fit_hits is not None:
        # Keep all selected digits, not one per PMT. The production fitter
        # performs its own per-PMT charge and timing aggregation.
        fit_hits.update(digi_hit_pmt=ids[keep], digi_hit_charge=charge[keep],
                        digi_hit_time=elapsed[(elapsed >= 0) & (elapsed < prompt_ns)])
    row.update(first_hit_start_ns=first_time,
               first_hit_window_pmts=int(np.unique(ids[eligible[relative_times < prompt_ns]]).size),
               densest_window_start_ns=burst.start_ns, densest_window_pmts=burst.n_pmts,
               first_to_densest_ns=burst.start_ns - first_time)
    # Repeated digits contribute charge but not extra direction/ring weight.
    ordered = keep[np.argsort(times[keep], kind="stable")]
    _, first = np.unique(ids[ordered], return_index=True)
    chosen = ordered[first]
    if clock_hist is not None:
        raw = np.asarray(event["digi_hit_time"], dtype=float).reshape(-1)[eligible]
        for name, values in [("Stored digit time", raw), ("Analysis clock (see summary)", times[eligible])]:
            counter = clock_hist.setdefault(name, np.zeros(len(CLOCK_EDGES_NS) + 2, dtype=int))
            counter[:-3] += np.histogram(values, bins=CLOCK_EDGES_NS)[0]
            counter[-3:] += [np.count_nonzero(values < CLOCK_EDGES_NS[0]),
                             np.count_nonzero(values > CLOCK_EDGES_NS[-1]),
                             np.count_nonzero(values < 0)]
        offsets = times[eligible] - burst.start_ns
        counter = clock_hist.setdefault("Relative to densest window",
                                        np.zeros(len(BURST_EDGES_NS) - 1, dtype=int))
        counter += np.histogram(offsets, bins=BURST_EDGES_NS)[0]
    if timing is not None and len(chosen) == 1:
        kind = "1 timed PMT overall" if row["timed_pmts"] == 1 else "2+ timed PMTs overall"
        counts = timing.setdefault(kind, np.zeros(len(TIMING_EDGES_NS), dtype=int))
        counts[:-1] += np.histogram(relative_times[relative_times < TIMING_EDGES_NS[-1]],
                                   bins=TIMING_EDGES_NS)[0]
        counts[-1] += np.count_nonzero(relative_times >= TIMING_EDGES_NS[-1])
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
    bounds = vertex_bounds if vertex_bounds is not None else event.get("vertex_bounds")
    if bounds is not None:
        row.update(fit_ring_vertex(xyz, times[chosen], bounds, cone_metrics))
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


def plot_selection_diagnostics(rows, timing, args):
    import matplotlib.pyplot as plt

    accepted = [r for r in rows if r["status"] != "fails_charge"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    ax = axes[0, 0]
    edges = np.histogram_bin_edges([r["total_charge"] for r in rows] + [args.charge_max], bins=80)
    ax.hist([r["total_charge"] for r in rows], bins=edges, histtype="step", label="All entries")
    ax.hist([r["total_charge"] for r in accepted], bins=edges, histtype="step", label="Charge selected")
    ax.axvline(args.charge_max, color="k", ls="--", label=f"Cut: {args.charge_max:g}")
    ax.set(xlabel="Total digitized charge", ylabel="Events / bin", yscale="log")
    ax.legend()

    ax = axes[0, 1]
    if accepted:
        limit = max(r["total_pmts"] for r in accepted)
        edges = np.arange(limit + 2) - .5
        for key, label in [("timed_pmts", "All valid hit times"), ("prompt_pmts", "Inside prompt window")]:
            ax.hist([r[key] for r in accepted], bins=edges, histtype="step", label=label)
        ax.set_yscale("log")
        ax.legend()
    ax.set(xlabel="Distinct PMTs (charge-selected events)", ylabel="Events / bin")

    ax = axes[1, 0]
    if accepted:
        ax.hexbin([r["timed_pmts"] for r in accepted], [r["prompt_pmts"] for r in accepted],
                  gridsize=45, mincnt=1, bins="log")
        ax.plot([0, limit], [0, limit], "k--", lw=1)
    ax.set(xlabel="Distinct PMTs at any valid hit time", ylabel="Distinct prompt PMTs")

    ax = axes[1, 1]
    for label, counts in sorted(timing.items()):
        ax.stairs(counts[:-1], TIMING_EDGES_NS, label=f"{label} ({counts[-1]:,} hits beyond view)")
    ax.axvline(args.prompt_ns, color="k", ls="--", label="First-hit window end (comparison)")
    ax.set(xlabel="Time since first valid digit (ns)", ylabel="Digits / 5 ns",
           title="Events with one selected PMT (first-digit clock)")
    if timing:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.savefig(args.output_dir / "charge_multiplicity_timing.png", dpi=150)
    plt.close(fig)

    truth = [r for r in rows if "pion_kinetic_energy_mev" in r]
    if truth:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        for ax, key, label in zip(axes.flat, ["total_pmts", "total_digits", "prompt_pmts", "prompt_digits"],
                                 ["Total distinct PMTs", "Total digits", "Prompt distinct PMTs", "Prompt digits"]):
            for sample in ("pi+", "pi-"):
                points = [(r["pion_kinetic_energy_mev"], r[key]) for r in truth
                          if r["sample"] == sample and key in r]
                if points:
                    ax.scatter(*np.asarray(points).T, s=9, alpha=.35, label=sample)
            ax.set(xlabel="True primary pion kinetic energy (MeV)", ylabel=label,
                   title="All scanned entries" if key.startswith("total") else "Charge-selected entries")
            if ax.collections:
                ax.legend()
        fig.savefig(args.output_dir / "pion_truth_energy_vs_hits.png", dpi=150)
        plt.close(fig)


def plot_clock_and_direction(rows, clocks, args):
    import matplotlib.pyplot as plt

    for group, hist in clocks.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        fig.suptitle(f"{group}: timing after charge cut; selection anchor: {args.prompt_anchor}")
        for ax, name in zip(axes.flat, ("Stored digit time", "Analysis clock (see summary)")):
            counts = hist[name]
            ax.stairs(counts[:-3], CLOCK_EDGES_NS)
            ax.axvline(0, color="k", ls="--")
            ax.set(title=f"{name}: {counts[-1]:,} digits below zero",
                   xlabel="Time (ns)", ylabel="Digits / 5 ns", yscale="log")
            ax.text(.98, .96, f"Outside view: {sum(counts[-3:-1]):,}",
                    transform=ax.transAxes, ha="right", va="top")
        ax = axes[1, 0]
        delays = [r["first_to_densest_ns"] for r in rows
                  if r["group"] == group and "first_to_densest_ns" in r]
        shown = [delay for delay in delays if delay <= 5000]
        ax.hist(shown, bins=np.linspace(0, 5000, 101), histtype="step")
        ax.set_title(f"{len(delays) - len(shown):,} events beyond 5000 ns")
        ax.axvline(args.prompt_ns, color="k", ls="--")
        ax.set(xlabel="Densest window start minus first digit (ns)", ylabel="Events / bin", yscale="log")
        ax = axes[1, 1]
        ax.stairs(hist["Relative to densest window"], BURST_EDGES_NS)
        ax.axvspan(0, args.prompt_ns, alpha=.2,
                   label="Selected window" if args.prompt_anchor == "densest" else "Densest window (comparison)")
        ax.set(xlabel="Time relative to densest window start (ns)", ylabel="Digits / 5 ns", yscale="log")
        ax.legend()
        safe = group.replace("+", "_plus").replace("-", "_minus").replace(": ", "_")
        fig.savefig(args.output_dir / f"prompt_clock_{safe}.png", dpi=150)
        plt.close(fig)

    truth = [r for r in rows if "truth_direction_z" in r]
    if truth:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        for sample in ("pi+", "pi-"):
            all_rows = [r for r in truth if r["sample"] == sample]
            accepted = [r for r in all_rows if r["status"] != "fails_charge"]
            paired = [r for r in accepted if r.get("mean_direction_z") is not None]
            for ax, subset, key, bounds in [
                (axes[0, 0], all_rows, "truth_direction_z", (-1, 1)),
                (axes[0, 1], accepted, "truth_direction_z", (-1, 1)),
                (axes[1, 0], all_rows, "truth_phi_deg", (-180, 180)),
            ]:
                if subset:
                    ax.hist([r[key] for r in subset], bins=np.linspace(*bounds, 25),
                            histtype="step", density=True, label=f"{sample} (n={len(subset)})")
            if paired:
                axes[1, 1].scatter([r["truth_direction_z"] for r in paired],
                                   [r["mean_direction_z"] for r in paired], s=8, alpha=.3, label=sample)
        for ax, title, xlabel in zip(
            axes.flat, ["All scanned", "Charge-selected", "All scanned", "Prompt-hit proxy versus truth"],
            ["True direction cos(angle to +z)"] * 2 + ["True azimuth (deg)", "True direction cos(angle to +z)"],
        ):
            ax.set(title=title, xlabel=xlabel,
                   ylabel="Prompt hit-ray cos(angle to +z)" if ax is axes[1, 1] else "Unit-area density")
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        fig.savefig(args.output_dir / "pion_truth_direction.png", dpi=150)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        for sample in ("pi+", "pi-"):
            fitted = [r for r in truth if r["sample"] == sample and "ring_axis_z" in r]
            if fitted:
                axes[0].scatter([r["truth_direction_z"] for r in fitted],
                                [r["ring_axis_z"] for r in fitted], s=9, alpha=.4,
                                label=f"{sample} (n={len(fitted)})")
                axes[1].scatter([r["ring_coverage_deg"] for r in fitted],
                                [r["ring_rms_deg"] for r in fitted], s=9, alpha=.4, label=sample)
        axes[0].plot([-1, 1], [-1, 1], "k--", lw=1)
        axes[0].set(xlim=(-1, 1), ylim=(-1, 1), xlabel="True pion direction cos(angle to +z)",
                    ylabel="Fitted ring axis cos(angle to +z)")
        axes[1].set(xlabel="Ring azimuthal coverage (deg)", ylabel="Ring angular RMS (deg)")
        for ax in axes:
            if ax.collections:
                ax.legend()
        fig.savefig(args.output_dir / "pion_truth_ring_axis.png", dpi=150)
        plt.close(fig)


def plot_free_vertex_comparison(rows, output):
    """Compare the same events under the two fits; truth never enters either fit."""
    import matplotlib.pyplot as plt

    clean = [r for r in rows if r.get("free_ring_status") == "converged"
             and not r["free_ring_at_vertex_bound"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(f"Movable vertex: {len(clean):,} converged fits away from vertex bounds")
    for ax, key, ylabel in [
        (axes[0, 0], "ring_axis_z", "Fixed-vertex ring axis z"),
        (axes[0, 1], "free_ring_axis_z", "Free-vertex ring axis z"),
    ]:
        paired = [r for r in clean if "truth_direction_z" in r and "ring_axis_z" in r]
        ax.scatter([r["truth_direction_z"] for r in paired], [r[key] for r in paired], s=8, alpha=.4)
        ax.plot([-1, 1], [-1, 1], "k--", lw=1)
        ax.set(xlabel="True pion direction z", ylabel=ylabel, xlim=(-1, 1), ylim=(-1, 1))
    paired = [r for r in clean if "truth_vertex_z_cm" in r]
    axes[1, 0].scatter([r["truth_vertex_z_cm"] for r in paired],
                       [r["free_ring_vertex_z_cm"] for r in paired], s=8, alpha=.4)
    axes[1, 0].set(xlabel="True pion start z (cm)", ylabel="Fitted vertex z (cm)")
    for seed in VERTEX_SEEDS_CM:
        subset = [r["free_ring_vertex_z_cm"] for r in clean if r["free_ring_seed_z_cm"] == seed[2]]
        if subset:
            axes[1, 1].hist(subset, bins=30, histtype="step", label=f"Seed z = {seed[2]:g} cm")
    axes[1, 1].set(xlabel="Fitted vertex z (cm)", ylabel="Events / bin")
    if clean:
        axes[1, 1].legend()
    fig.savefig(output / "free_vertex_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pi-plus", "pi-minus", "gamma"):
        parser.add_argument(f"--{flag}", type=Path, default=[], nargs="+")
    parser.add_argument("--vertex-cm", type=float, nargs=3, required=True,
                        metavar=("X", "Y", "Z"), help="Common nominal vertex in WCSim coordinates")
    parser.add_argument("--charge-max", type=float, default=1500)
    parser.add_argument("--prompt-ns", type=float, default=50)
    parser.add_argument("--anchor-search-ns", type=float,
                        help="Find the densest burst with this width, then retain only "
                             "the first --prompt-ns from its start (default: same width)")
    parser.add_argument("--free-vertex", action="store_true",
                        help="Also fit a movable vertex from the best of three longitudinal seeds")
    parser.add_argument("--prompt-anchor", choices=("densest", "first-hit"), default="densest",
                        help="Use the window with most distinct PMTs, or reproduce the old first-hit cut")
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
    parser.add_argument("--export-licketyfit-input", action="store_true",
                        help="Export the exact selected digits for the production WCSim fitter")
    args = parser.parse_args()
    if (not np.isfinite([*args.vertex_cm, args.charge_max, args.prompt_ns]).all()
            or min(args.charge_max, args.prompt_ns, args.max_events_per_file) <= 0):
        parser.error("vertex must be finite and charge, time and event limits must be positive")
    if args.anchor_search_ns is not None and (
        args.prompt_anchor != "densest" or not np.isfinite(args.anchor_search_ns)
        or args.anchor_search_ns < args.prompt_ns
    ):
        parser.error("--anchor-search-ns requires the densest anchor and a finite width >= --prompt-ns")
    samples = {"pi+": args.pi_plus, "pi-": args.pi_minus, "gamma": args.gamma}
    if not any(samples.values()):
        parser.error("supply at least one sample with --pi-plus, --pi-minus, or --gamma")
    if (args.gamma_root_truth or args.gamma_truth_csv) and not args.gamma:
        parser.error("gamma truth options require --gamma input")
    if args.gamma_root_truth and (args.gamma_truth_csv or any(p.suffix.lower() != ".root" for p in args.gamma)):
        parser.error("--gamma-root-truth requires ROOT gamma input and no truth CSV")
    geometry = None
    vertex_bounds = None
    if any(p.suffix.lower() == ".npz" for files in samples.values() for p in files):
        if args.geofile is None:
            parser.error("--geofile is required for NPZ input")
        table = np.loadtxt(args.geofile, skiprows=5, usecols=(0, 3, 4, 5), ndmin=2)
        geometry = {int(row[0]) - args.npz_tube_offset: row[1:] for row in table}
        if args.free_vertex:
            vertex_bounds = (table[:, 1:].min(axis=0), table[:, 1:].max(axis=0))
    truth = {}
    if args.gamma_truth_csv:
        with args.gamma_truth_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (Path(row["input_file"]).resolve(), int(row["event_index"]))
                truth[key] = row["production_class"]
    rows = []
    exported = {}
    timing = {}
    clocks = {}
    cutflow = {}
    for sample, paths in samples.items():
        for path in paths:
            if path.suffix.lower() not in {".root", ".npz"}:
                parser.error(f"Expected a ROOT or NPZ file: {path}")
            print(f"{sample}: reading {path}", flush=True)
            resolved = path.resolve()
            use_root_truth = sample == "gamma" and args.gamma_root_truth
            for entry, event, xyz, event_truth in events(
                path, args.max_events_per_file, gamma_truth=use_root_truth,
                pion_truth=sample in {"pi+", "pi-"},
                free_vertex=args.free_vertex,
            ):
                group = sample
                if sample == "gamma" and args.gamma_truth_csv:
                    group = "gamma: " + truth.get((resolved, entry), "unmatched")
                if use_root_truth:
                    group = "gamma: " + event_truth["production_class"]
                fit_hits = {} if args.export_licketyfit_input else None
                try:
                    row = measure(event, xyz, geometry, np.asarray(args.vertex_cm),
                                  args.charge_max, args.prompt_ns, args.time_mode, timing,
                                  clocks.setdefault(group, {}), prompt_anchor=args.prompt_anchor,
                                  vertex_bounds=vertex_bounds if xyz is None else None,
                                  fit_hits=fit_hits, anchor_search_ns=args.anchor_search_ns)
                except ValueError as exc:
                    raise ValueError(f"{path}, entry {entry}: {exc}") from exc
                if fit_hits and row["status"] == "prompt":
                    records = exported.setdefault(sample, [])
                    row["licketyfit_event_index"] = len(records)
                    records.append(fit_hits)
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
    for sample, records in exported.items():
        columns = {}
        for key in FIT_FIELDS:
            column = np.empty(len(records), dtype=object)
            for index, record in enumerate(records):
                column[index] = record[key]
            columns[key] = column
        label = {"pi+": "pi_plus", "pi-": "pi_minus", "gamma": "gamma"}[sample]
        np.savez_compressed(args.output_dir / f"licketyfit_{label}.npz", **columns)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output_dir / "event_topology.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"vertex_wcsim_cm": args.vertex_cm, "charge_max_exclusive": args.charge_max,
               "prompt_window_ns": args.prompt_ns,
               "anchor_search_ns": args.anchor_search_ns or args.prompt_ns,
               "time_mode_requested": args.time_mode,
               "prompt_anchor": args.prompt_anchor,
               "free_vertex_seeds_cm": VERTEX_SEEDS_CM if args.free_vertex else None,
               "free_vertex_status": dict(Counter(r.get("free_ring_status", "not_attempted") for r in rows))
               if args.free_vertex else None,
               "prompt_anchor_comparison": {
                   group: {
                       key: sum(r.get(key, 0) >= 4 for r in rows if r["group"] == group)
                       for key in ("first_hit_window_pmts", "densest_window_pmts")
                   }
                   for group in cutflow
               },
               "time_modes_used": Counter(r["time_mode"] for r in rows if "time_mode" in r),
               "entries_with_pion_truth_energy": dict(Counter(
                   r["sample"] for r in rows if "pion_kinetic_energy_mev" in r)),
               "one_prompt_pmt_timing_overflow_digits": {
                   k: int(v[-1]) for k, v in timing.items()},
               "cutflow": cutflow}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(rows, args.output_dir)
    plot_selection_diagnostics(rows, timing, args)
    plot_clock_and_direction(rows, {k: v for k, v in clocks.items() if v}, args)
    if args.free_vertex:
        plot_free_vertex_comparison(rows, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
