"""Compare blind and lower-NLL pion picks against pre-labelled truth cohorts."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path, help="events.csv from review_pion_pilot.py")
    p.add_argument("topology", type=Path)
    p.add_argument("competition", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--truth-y-offset-mm", type=float, default=424.763)
    a = p.parse_args()
    def read(path, key):
        with path.open(newline="", encoding="utf-8") as handle:
            return {int(r[key]): r for r in csv.DictReader(handle)}
    base = read(a.baseline, "original_entry")
    truth = read(a.topology, "event_index")
    comp = json.loads(a.competition.read_text())
    entries = [r["original_entry"] for r in comp]
    if len(entries) != len(base) or set(entries) != base.keys() or not base.keys() <= truth.keys():
        p.error("Expected one competition record per reviewed event")
    rows = []
    for r in comp:
        i = r["original_entry"]
        b, t = base[i], truth[i]
        before = float(b["direction_deg"]), float(b["vertex_mm"])
        after = before
        if r["winner"] == "ring_seed":
            x = r["challenger_estimates"]
            cz = float(t["truth_direction_z"])
            phi = math.radians(float(t["truth_phi_deg"]))
            transverse = math.sqrt(max(0., 1-cz*cz))
            axis = (transverse*math.cos(phi), transverse*math.sin(phi), cz)
            direction = [x[f"c{k}"] for k in "xyz"]
            dot = sum(d*u for d, u in zip(direction, axis)) / math.hypot(*direction)
            angle = math.degrees(math.acos(max(-1., min(1., dot))))
            vertex = [10*float(t[f"truth_vertex_{k}_cm"]) + (a.truth_y_offset_mm if k == "y" else 0.)
                      for k in "xyz"]
            after = angle, math.dist(vertex, [x[f"{k}0"] for k in "xyz"])
        rows.append(dict(original_entry=i, category=b["category"], winner=r["winner"],
                         compared="challenger_nll" in r, ring_status=r["ring_status"],
                         delta_nll=r.get("delta_nll"), error=r.get("error"),
                         before=before, after=after))
    def describe(group, key):
        return dict(median_direction_deg=median(row[key][0] for row in group),
                    median_vertex_mm=median(row[key][1] for row in group),
                    within_20deg_and_300mm=sum(d <= 20 and v <= 300 for d,v in (r[key] for r in group)))
    report = {}
    for label in ("all", *sorted({r["category"] for r in rows})):
        group = [r for r in rows if label == "all" or r["category"] == label]
        report[label] = dict(events=len(group), compared=sum(r["compared"] for r in group),
                             challenger_wins=sum(r["winner"] == "ring_seed" for r in group),
                             direction_improved=sum(r["after"][0] < r["before"][0] for r in group),
                             vertex_improved=sum(r["after"][1] < r["before"][1] for r in group),
                             blind=describe(group, "before"), lower_nll=describe(group, "after"))
    with a.output.open("x", encoding="utf-8") as handle:
        json.dump(dict(summary=report, events=rows), handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
