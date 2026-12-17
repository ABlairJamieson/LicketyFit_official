#!/usr/bin/env python3
"""Show selected WCSim skim hits on the bundled WCTE event display."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

PION_MASS_MEV = 139.57039
# Same WCSim-to-WCTE vertical origin shift as the existing 3D display.
WCTE_Y_OFFSET_MM = 424.763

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


def cone_rays(direction, kinetic_energy, refractive_index, mass_mev=PION_MASS_MEV):
    """Sample the initial Cherenkov cone as unit rays."""
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0 or not np.isfinite(kinetic_energy) or kinetic_energy <= 0:
        return None
    gamma = 1 + kinetic_energy / mass_mev
    beta = np.sqrt(1 - gamma**-2)
    if refractive_index * beta <= 1:
        return None
    opening = np.arccos(1 / (refractive_index * beta))
    axis = direction / norm
    u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    phi = np.linspace(0, 2 * np.pi, 1441)
    rays = np.cos(opening) * axis + np.sin(opening) * (
        np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)
    return np.degrees(opening), rays


def cylinder_intersections(vertex, rays, radius, bottom, top):
    """First positive intersection on a closed cylinder around native +y."""
    vxz = vertex[[0, 2]]
    rxz = rays[:, [0, 2]]
    a = np.sum(rxz**2, axis=1)
    b = rxz @ vxz
    disc = b*b - a * (vxz @ vxz - radius**2)
    root = np.sqrt(np.maximum(disc, 0))
    candidates = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for delta in (-root, root):
            t = (-b + delta) / a
            y = vertex[1] + t * rays[:, 1]
            candidates.append(np.where((a > 0) & (disc >= 0) & (t > 0)
                                       & (y >= bottom) & (y <= top), t, np.inf))
        for y in (bottom, top):
            t = (y - vertex[1]) / rays[:, 1]
            r2 = np.sum((vxz + t[:, None] * rxz)**2, axis=1)
            candidates.append(np.where((t > 0) & (r2 <= radius**2), t, np.inf))
    candidates = np.array(candidates)
    best = np.argmin(candidates, axis=0)
    t = candidates[best, np.arange(len(rays))]
    surface = np.where(np.isfinite(t), np.maximum(best - 1, 0), -1)
    return vertex + np.where(np.isfinite(t), t, np.nan)[:, None] * rays, surface


def project_cone(vertex, rays, mapping_path, layout):
    """Project the idealized wall through the standard display's module anchors."""
    table = np.loadtxt(mapping_path, usecols=(1, 2, 3, 4, 5, 7), ndmin=2)
    centers = table[table[:, 1] == 1]
    xy = layout[centers[:, 0].astype(int), 1:3]
    xyz, normal_y = centers[:, 2:5], centers[:, 5]
    barrel = np.abs(normal_y) < .5
    caps = (normal_y > .5, normal_y < -.5)
    radius = np.median(np.linalg.norm(xyz[barrel][:, [0, 2]], axis=1))
    bottom, top = (np.median(xyz[mask, 1]) for mask in caps)
    points, surface = cylinder_intersections(vertex, rays, radius, bottom, top)
    out = np.full((len(points), 2), np.nan)

    def azimuth(p):
        return np.arctan2(p[:, 0], p[:, 2])

    row = barrel & (xy[:, 1] == np.min(xy[barrel, 1]))
    order = np.argsort(xy[row, 0])
    angles = np.unwrap(azimuth(xyz[row])[order])
    x = xy[row, 0][order]
    slope, intercept = np.polyfit(angles, x, 1)
    period = abs(slope) * 2 * np.pi
    seam = x[0] - .5
    mask = surface == 0
    out[mask, 0] = seam + (slope * azimuth(points[mask]) + intercept - seam) % period
    out[mask, 1] = np.polyval(np.polyfit(xyz[barrel, 1], xy[barrel, 1], 1), points[mask, 1])
    for i, cap in enumerate(caps, 1):
        def affine(p):
            return np.column_stack((p[:, 0], p[:, 2], np.ones(len(p))))
        transform = np.linalg.lstsq(affine(xyz[cap]), xy[cap], rcond=None)[0]
        out[surface == i] = affine(points[surface == i]) @ transform
    breaks = np.flatnonzero((surface[1:] != surface[:-1])
                            | (np.abs(np.diff(out[:, 0])) > period / 2)) + 1
    return [segment for segment in np.split(out, breaks) if len(segment) >= 2 and np.isfinite(segment).all()]


def overlay_cones(ax, row, mapping_path, fit_frame, refractive_index):
    from scripts.plot_event import _event_display

    layout = _event_display().mPMT_2D_projection
    dz = np.clip(float(row["truth_direction_z"]), -1., 1.)
    phi = np.radians(float(row["truth_phi_deg"]))
    transverse = np.sqrt(1 - dz**2)
    hypotheses = [
        ("Truth", "cyan", "-", np.array([float(row[f"truth_vertex_{k}_cm"]) for k in "xyz"]),
         [transverse * np.cos(phi), transverse * np.sin(phi), dz],
         float(row["pion_kinetic_energy_mev"])),
    ]
    fit_keys = ("fit_x", "fit_y", "fit_z", "fit_cx", "fit_cy", "fit_cz")
    fit_energy = [float(row[k]) for k in ("fit_initial_kinetic_energy_mev", "fit_range_equivalent_ke_mev")
                  if row.get(k) not in (None, "")]
    ke = next((value for value in fit_energy if np.isfinite(value) and value > 0), np.nan)
    if all(row.get(k) not in (None, "") for k in fit_keys):
        vertex = np.array([float(row[k]) for k in fit_keys[:3]])
        if fit_frame == "wcte":
            vertex[1] -= WCTE_Y_OFFSET_MM
        if np.isfinite(vertex).all():
            hypotheses.append(("Fit", "lime", "--", vertex / 10,
                               [float(row[k]) for k in fit_keys[3:]], ke))
    notes = [] if len(hypotheses) == 2 else ["Fit: no finite fitted vertex/direction"]
    for name, color, linestyle, vertex, direction, energy in hypotheses:
        cone = cone_rays(direction, energy, refractive_index)
        if cone is None:
            notes.append(f"{name}: no cone (missing parameters or below threshold)")
            continue
        opening, rays = cone
        axis = np.asarray(direction, dtype=float)
        axis /= np.linalg.norm(axis)
        theta = np.degrees(np.arccos(np.clip(axis[2], -1., 1.)))
        phi = np.degrees(np.arctan2(axis[1], axis[0]))
        label = f"{name}: opening {opening:.1f}° | θ {theta:.1f}°, φ {phi:.1f}°"
        segments = project_cone(vertex, rays, mapping_path, layout)
        if not segments:
            notes.append(f"{name}: no wall intersection")
        for i, segment in enumerate(segments):
            ax.plot(*segment.T, linestyle=linestyle, color=color, lw=.85, alpha=.85,
                    label=label if i == 0 else None)
    ax.set_xlabel(f"Initial cone on idealized cylinder and endcaps; n={refractive_index:g}"
                  + ("\n" + "; ".join(notes) if notes else ""), color="white", fontsize=8)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=8, facecolor="black", labelcolor="white")


def draw_standard_event(row, ids, charge, output, mapping_path, pmt_id_offset, cone_options=None):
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
    fig, ax = plot_event(np.column_stack((ids, charge)), pmt_id_mode="wcsim",
                        mapping_path=mapping_path, pmt_id_offset=pmt_id_offset,
                        quantity="charge", color_label="Summed skim charge", show=False)
    try:
        index = int(row["fit_input_event_index"])
        fig.suptitle(f"Original entry {row['event_index']} | skim entry {index} | "
                     f"true KE {float(row['pion_kinetic_energy_mev']):.1f} MeV | "
                     f"true direction z {float(row['truth_direction_z']):+.2f}", color="white")
        suffix = "wcte"
        if cone_options is not None:
            overlay_cones(ax, row, mapping_path, *cone_options)
            suffix = "wcte_cones"
        fig.savefig(output / f"pion_skim_{index:04d}_{suffix}.png", dpi=150, bbox_inches="tight")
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
    parser.add_argument("--cone-overlay", action="store_true", help="Overlay truth and fitted cone footprints")
    parser.add_argument("--fit-frame", choices=("wcte", "wcsim"), default="wcte",
                        help="Coordinate frame of saved fitted vertex (in mm)")
    parser.add_argument("--cone-index", type=float, default=1.333)
    parser.add_argument("--npz-tube-offset", type=int, default=1)
    parser.add_argument("--skim-entry", type=int, nargs="+", help="Specific skim indices instead of automatic examples")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.truth_angle_diagnostics and args.geofile is None:
        parser.error("--truth-angle-diagnostics requires --geofile")
    if not (np.isfinite(args.cone_index) and args.cone_index > 1):
        parser.error("cone-index must be finite and exceed 1")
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
        options = (args.fit_frame, args.cone_index) if args.cone_overlay else None
        draw_standard_event(row, pmt, charge, args.output_dir, args.mapping_file,
                            args.npz_tube_offset, options)
        if args.truth_angle_diagnostics:
            draw_event(row, table[:, 1:], positions, pmt, charge, time, args.output_dir)
        print(f"Displayed skim {i} (original entry {row['event_index']})")


if __name__ == "__main__":
    main()
