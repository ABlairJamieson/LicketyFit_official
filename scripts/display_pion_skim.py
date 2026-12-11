#!/usr/bin/env python3
"""Show selected WCSim skim hits on the bundled WCTE event display."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pick_examples(rows):
    """Pick high-multiplicity examples in four truth/reconstruction groups."""
    groups = {}
    for row in rows:
        if row["selected"] != "True":
            continue
        truth, fit = float(row["truth_direction_z"]), float(row["fit_cz"])
        if not np.isfinite([truth, fit]).all():
            continue
        # Skip nearly transverse cases when automatically sampling hemispheres.
        if abs(truth) < .25 or abs(fit) < .25:
            continue
        key = (truth > 0, truth * fit > 0)
        if key not in groups or int(row["prompt_pmts"]) > int(groups[key]["prompt_pmts"]):
            groups[key] = row
    return [groups[k] for k in sorted(groups)]


def beam_angles(rays):
    """Return azimuth about +z and cosine to +z for nonzero rays."""
    return (np.degrees(np.arctan2(rays[:, 1], rays[:, 0])),
            np.clip(rays[:, 2] / np.linalg.norm(rays, axis=1), -1, 1))


def draw_standard_event(row, ids, charge, output, mapping_path, pmt_id_offset):
    """Use the same detector display and PMT conventions as the LF notebook."""
    import matplotlib.pyplot as plt
    from scripts.plot_event import load_wcsim_to_wcte_mapping, plot_event

    mapping = load_wcsim_to_wcte_mapping(mapping_path)
    tubes = np.unique(ids) + pmt_id_offset
    invalid = [int(tube) for tube in tubes if int(tube) not in mapping
               or not (0 <= mapping[int(tube)] // 100 < 106 and mapping[int(tube)] % 100 < 19)]
    if invalid:
        raise ValueError(f"PMT tubes missing or invalid in display mapping: {invalid[:10]}")
    if len({mapping[int(tube)] for tube in tubes}) != len(tubes):
        raise ValueError("Multiple hit tubes map to the same display PMT")
    fig, _ = plot_event(np.column_stack((ids, charge)), pmt_id_mode="wcsim",
                        mapping_path=mapping_path, pmt_id_offset=pmt_id_offset,
                        quantity="charge", color_label="Summed skim charge", show=False)
    try:
        index = int(row["fit_input_event_index"])
        fig.suptitle(f"Original entry {row['event_index']} | skim entry {index} | "
                     f"true KE {float(row['pion_kinetic_energy_mev']):.1f} MeV | "
                     f"true direction z {float(row['truth_direction_z']):+.2f}")
        fig.savefig(output / f"pion_skim_{index:04d}_wcte.png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def draw_event(row, pmts, positions, ids, charge, time, output):
    import matplotlib.pyplot as plt

    unique, inverse = np.unique(ids, return_inverse=True)
    hits = np.asarray([positions[int(pmt)] for pmt in unique])
    summed = np.bincount(inverse, weights=charge)
    earliest = np.full(len(unique), np.inf)
    np.minimum.at(earliest, inverse, time)
    vertex = np.array([float(row[f"truth_vertex_{k}_cm"]) for k in "xyz"])
    dz = np.clip(float(row["truth_direction_z"]), -1., 1.)
    phi = np.radians(float(row["truth_phi_deg"]))
    transverse = np.sqrt(1 - dz**2)
    axis = np.array([transverse * np.cos(phi), transverse * np.sin(phi), dz])
    rays = hits - vertex
    norms = np.linalg.norm(rays, axis=1)
    good = norms > 0
    angles = np.degrees(np.arccos(np.clip((rays[good] / norms[good, None]) @ axis, -1, 1)))
    fig = plt.figure(figsize=(12, 9), layout="constrained")
    index = int(row["fit_input_event_index"])
    title = (f"Original entry {row['event_index']} | skim entry {index} | "
             f"true KE {float(row['pion_kinetic_energy_mev']):.1f} MeV | "
             f"true z direction {dz:+.2f}, fit {float(row['fit_cz']):+.2f}")
    fig.suptitle(title)
    for panel, values, label in [
        (1, summed, "Summed digitized charge per PMT"),
        (2, earliest, "First skim digit per PMT (ns)"),
    ]:
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        ax.scatter(*pmts.T, s=2, c=".65", alpha=.25)
        points = ax.scatter(*hits.T, c=values, s=15, cmap="viridis", depthshade=False)
        ax.scatter(*vertex, marker="*", s=90, color="crimson", label="True pion start")
        ax.quiver(*vertex, *axis, length=35, color="crimson", label="True direction")
        ax.set(xlabel="x (cm)", ylabel="y (cm)", zlabel="z (cm)")
        ax.set_box_aspect(np.ptp(pmts, axis=0))
        ax.legend(fontsize=8)
        fig.colorbar(points, ax=ax, shrink=.65, label=label)
    ax = fig.add_subplot(2, 2, 3)
    ax.hist(angles, bins=np.linspace(0, 180, 73), histtype="step")
    ax.set(xlabel="PMT ray angle to true pion direction (deg)", ylabel="Distinct PMTs / bin",
           title="Rays drawn from true pion start")
    ax = fig.add_subplot(2, 2, 4)
    ax.scatter(earliest[good], angles, c=summed[good], s=10, cmap="viridis")
    ax.set(xlabel="First skim digit per PMT (ns)", ylabel="PMT ray angle (deg)",
           title="Does a narrow band appear in early hits?")
    fig.savefig(output / f"pion_skim_{index:04d}.png", dpi=150)
    plt.close(fig)

    # Rays originate at the true start, but the angular axes never rotate.
    detector_rays = pmts - vertex
    detector_phi, detector_cos = beam_angles(detector_rays[np.linalg.norm(detector_rays, axis=1) > 0])
    hit_phi, hit_cos = beam_angles(rays[good])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained", sharey=True)
    fig.suptitle(title + "\nPMT rays from true pion start; polar axis fixed along beam (+z)")
    for ax, values, label in [
        (axes[0], summed, "Summed digitized charge per PMT"),
        (axes[1], earliest, "First skim digit per PMT (ns)"),
    ]:
        ax.scatter(detector_phi, detector_cos, s=6, color=".8", label="All PMT positions")
        points = ax.scatter(hit_phi, hit_cos, c=values[good], s=16, cmap="viridis")
        ax.scatter(np.degrees(phi), dz, marker="*", s=160, color="crimson",
                   edgecolors="white", linewidths=.8, zorder=5, label="True pion direction")
        ax.set(xlim=(-180, 180), ylim=(-1.03, 1.03),
               xlabel="Azimuth phi about beam +z (deg)")
        ax.legend(loc="lower left", fontsize=8)
        fig.colorbar(points, ax=ax, label=label)
    axes[0].set_ylabel("cos(theta) relative to beam +z")
    fig.savefig(output / f"pion_skim_{index:04d}_angles.png", dpi=150)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skim", type=Path, help="Trusted licketyfit_pi_plus.npz")
    parser.add_argument("postfit_csv", type=Path, help="postfit_events.csv for this skim fit")
    from scripts.plot_event import DEFAULT_MAPPING_PATH
    parser.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING_PATH,
                        help="WCSim tube-to-WCTE channel map; use the same one as the fit")
    parser.add_argument("--geofile", type=Path,
                        help="Geometry for optional --truth-angle-diagnostics only")
    parser.add_argument("--truth-angle-diagnostics", action="store_true",
                        help="Also render the custom 3D and truth-angle diagnostics")
    parser.add_argument("--npz-tube-offset", type=int, default=1)
    parser.add_argument("--skim-entry", type=int, nargs="+", help="Specific skim indices instead of automatic examples")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.truth_angle_diagnostics and args.geofile is None:
        parser.error("--truth-angle-diagnostics requires --geofile")
    with args.postfit_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.skim_entry is None:
        examples = pick_examples(rows)
    else:
        lookup = {int(r["fit_input_event_index"]): r for r in rows}
        examples = [lookup[index] for index in args.skim_entry]
    if not examples:
        parser.error("No display examples found; check the selection or specify --skim-entry")
    if args.truth_angle_diagnostics:
        table = np.loadtxt(args.geofile, skiprows=5, usecols=(0, 3, 4, 5), ndmin=2)
        positions = {int(row[0]) - args.npz_tube_offset: row[1:] for row in table}
    with np.load(args.skim, allow_pickle=True) as data:
        ids, charges, times = (data[f"digi_hit_{key}"] for key in ("pmt", "charge", "time"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in examples:
        i = int(row["fit_input_event_index"])
        if not 0 <= i < len(ids):
            raise ValueError(f"Skim index {i} outside file")
        pmt, charge, time = (np.asarray(col[i], dtype=dtype).reshape(-1)
                             for col, dtype in [(ids, int), (charges, float), (times, float)])
        if (len(pmt) != int(row["prompt_digits"]) or len(np.unique(pmt)) != int(row["prompt_pmts"])
                or not np.isclose(charge.sum(), float(row["prompt_charge"]))):
            raise ValueError(f"Skim entry {i} does not match the post-fit CSV")
        draw_standard_event(row, pmt, charge, args.output_dir, args.mapping_file, args.npz_tube_offset)
        if args.truth_angle_diagnostics:
            draw_event(row, table[:, 1:], positions, pmt, charge, time, args.output_dir)
        print(f"Displayed skim {i} (original entry {row['event_index']})")


if __name__ == "__main__":
    main()
