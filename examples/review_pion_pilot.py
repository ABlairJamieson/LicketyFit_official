"""Score the fixed pion pilot and render WCTE charge and primary-light displays."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from event_display.EventDisplay import EventDisplay


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def cone_angle(ke, mass=139.57039):
    if not np.isfinite(ke) or ke <= 0:
        return None
    beta = np.sqrt(1 - (mass / (mass + ke)) ** 2)
    return np.degrees(np.arccos(1 / (1.333 * beta))) if beta * 1.333 > 1 else None


def angular_coordinates(positions, origin, axis):
    rays = unit(positions - origin)
    transverse = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    return (np.degrees(np.arctan2(rays @ np.cross(axis, transverse), rays @ transverse)),
            np.degrees(np.arccos(np.clip(rays @ axis, -1, 1))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path, help="Trusted original DataTools NPZ")
    p.add_argument("topology", type=Path)
    p.add_argument("skim", type=Path, help="Trusted digit-only trigger skim")
    p.add_argument("entries", type=Path, help="Skim-to-original JSON")
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.topology.open(newline="") as f:
        truth = {int(r["event_index"]): r for r in csv.DictReader(f)}
    entries = json.loads(args.entries.read_text())
    fits = json.loads(args.results.read_text())
    if len(entries) != 50 or len(set(entries)) != 50 or fits["run"]["truth_used_for_fit"]:
        p.error("Expected the 50-event blind pilot")
    if set(entries) != set(truth) or fits["run"]["settings"]["particle"] != "pion":
        p.error("Expected matching original entries and a pion fit")
    events = {e["index"]: e for e in fits["events"]}
    if set(events) != set(range(50)):
        p.error("Fit results do not cover the same 50 skim slots")
    mapping = np.loadtxt(ROOT / "licketyfit/data/detectors/wcte_mapping.txt")
    geom = {int(r[0])-1: (int(r[1])*19+int(r[2])-1, r[3:6]*10) for r in mapping}
    with np.load(ROOT / "licketyfit/data/detectors/wcte_simulation.npz") as layout:
        y = np.mean([layout["water_prism_y_min_mm"].item(), layout["water_prism_y_max_mm"].item()])
    shift = np.array([0., y, 0.])
    fields = ("trigger_time", "true_hit_time", "true_hit_pmt", "true_hit_parent",
              "track_pid", "track_id", "track_parent", "track_flag")
    with np.load(args.npz, allow_pickle=True) as data:
        cols = {key: data[key][entries] for key in fields}
    with np.load(args.skim, allow_pickle=True) as data:
        digit_ids, charges = data["digi_hit_pmt"], data["digi_hit_charge"]
    display = EventDisplay()
    display.load_mPMT_positions("mPMT_2D_projection_angles.csv")
    xy = display.coordinates_eachChannel()
    coords = np.array([geom[j][1] for j in geom])
    channels = np.array([geom[j][0] for j in geom])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, entry in enumerate(entries):
        t = truth[entry]
        trigger = cols["trigger_time"][i][0]
        gate = (cols["true_hit_time"][i] >= trigger) & (cols["true_hit_time"][i] < trigger + 20)
        pid = cols["track_id"][i][(cols["track_pid"][i] == 211) & (cols["track_parent"][i] == 0)
                                  & (cols["track_flag"][i] == 0)].item()
        photons = Counter(map(int, cols["true_hit_pmt"][i][gate & (cols["true_hit_parent"][i] == pid)]))
        fraction = sum(photons.values()) / max(1, int(gate.sum()))
        origin = 10 * np.array([float(t[f"truth_vertex_{a}_cm"]) for a in "xyz"])
        z, phi = float(t["truth_direction_z"]), np.radians(float(t["truth_phi_deg"]))
        axis = np.array([np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z])
        opening = cone_angle(float(t["pion_kinetic_energy_mev"]))
        ids = [j for j in photons if j in geom]
        az, angle = angular_coordinates(np.array([geom[j][1] for j in ids]).reshape(-1, 3), origin, axis)
        on_cone = abs(angle - opening) <= 10
        arc_pmts = int(on_cone.sum())
        sectors = len(set(((az[on_cone]+180)//45).astype(int) % 8))
        clear = fraction > 0.5 and arc_pmts >= 15 and sectors >= 3
        label = "clear-ring proxy" if clear else "ambiguous"
        fit = events[i].get("fit", {}).get("estimates")
        row = dict(original_entry=entry, skim_entry=i, category=label, primary_fraction=fraction,
                   near_cone_pmts=arc_pmts, occupied_45deg_sectors=sectors, status=events[i]["status"],
                   direction_deg=None, vertex_mm=None, ke_error_mev=None)
        if fit:
            fitted_origin = np.array([fit[f"{a}0"] for a in "xyz"]) - shift
            fitted_axis = unit(np.array([fit[f"c{a}"] for a in "xyz"]))
            fit_opening = cone_angle(fit["initial_kinetic_energy_mev"])
            row.update(direction_deg=float(np.degrees(np.arccos(np.clip(axis @ fitted_axis, -1, 1)))),
                       vertex_mm=float(np.linalg.norm(fitted_origin-origin)),
                       ke_error_mev=float(fit["initial_kinetic_energy_mev"])-float(t["pion_kinetic_energy_mev"]))
        rows.append(row)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        for ax, weights, title in ((axes[0], Counter(), "Trigger digit charge (PE)"),
                                   (axes[1], photons, "Primary pion photons")):
            if ax is axes[0]:
                for j, q in zip(digit_ids[i], charges[i], strict=True):
                    weights[int(j)] += float(q)
            ax.scatter(*xy[channels].T, s=2, color="0.85")
            active = [j for j in weights if j in geom]
            if active:
                points = xy[[geom[j][0] for j in active]]
                artist = ax.scatter(*points.T, c=[weights[j] for j in active], s=10, cmap="viridis")
                fig.colorbar(artist, ax=ax, shrink=.65)
            for v, d, theta, color, text in (
                [(origin, axis, opening, "deepskyblue", "Truth")]
                + ([(fitted_origin, fitted_axis, fit_opening, "orangered", "Fit")] if fit else [])):
                if theta is not None:
                    _, radial = angular_coordinates(coords, v, d)
                    selected = abs(radial-theta) <= 2
                    ax.scatter(*xy[channels[selected]].T, s=18, facecolors="none", edgecolors=color,
                               linewidths=.65, label=text)
            ax.set(title=title, aspect="equal")
            ax.legend(loc="upper left")
        axes[2].scatter(az, angle, s=[min(60, 5+photons[j]) for j in ids], alpha=.6)
        axes[2].axhline(opening, color="deepskyblue")
        axes[2].axhspan(opening-10, opening+10, color="deepskyblue", alpha=.13)
        axes[2].set(xlabel="Azimuth about initial pion axis (deg)", ylabel="Ray angle to axis (deg)",
                    title="Primary light in truth-axis coordinates", xlim=(-180, 180), ylim=(0, 180))
        errors = (f" | {row['direction_deg']:.1f}° / {row['vertex_mm']:.0f} mm"
                  if fit else " | fit failed")
        fig.suptitle(f"Entry {entry} | {label} | {fraction:.0%} primary photons{errors}")
        fig.savefig(args.output / f"entry_{entry:04d}.png", dpi=115)
        plt.close(fig)
    with (args.output / "events.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for label in ("all", "clear-ring proxy", "ambiguous"):
        cohort = [r for r in rows if label == "all" or r["category"] == label]
        good = [r for r in cohort if r["direction_deg"] is not None]
        summary[label] = dict(events=len(cohort), fitted=len(good),
                              within_20deg_and_300mm=sum(r["direction_deg"] <= 20 and r["vertex_mm"] <= 300 for r in good))
        for field in ("direction_deg", "vertex_mm", "ke_error_mev"):
            summary[label][field] = dict(zip(("median", "p68"), map(float, np.percentile([r[field] for r in good], [50, 68])))) if good else None
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
