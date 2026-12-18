"""Compare truth correlations for blind, ring-only and same-hit NLL winners."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("topology", "baseline", "competition", "summary", "output"):
        p.add_argument(name)
    a = p.parse_args()
    with open(a.topology, newline="") as f:
        truth = {int(r["event_index"]): r for r in csv.DictReader(f)}
    def load(path):
        with open(path) as f:
            return json.load(f)
    baseline = {r["index"]: r["fit"]["estimates"] for r in load(a.baseline)["events"]}
    comp = {r["original_entry"]: r for r in load(a.competition)}
    cohorts = load(a.summary)["events"]
    fig, panels = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for col, (field, key, scale, label, identity) in enumerate((
        ("truth_direction_z", "cz", 1, r"Direction $c_z$", (-1, 1)),
        ("truth_vertex_z_cm", "z0", 10, "Vertex z (mm)", None),
        ("pion_kinetic_energy_mev", "initial_kinetic_energy_mev", 1, "Kinetic energy (MeV)", (150, 300)),
    )):
        for k, ax in enumerate(panels[:, col]):
            for j, cohort in enumerate(("clear-ring proxy", "ambiguous")):
                x, y = [], []
                for row in cohorts:
                    if row["category"] != cohort:
                        continue
                    entry = row["original_entry"]
                    t = truth[entry]
                    c = comp[entry]
                    fit = (c["challenger_estimates"] if k and row["winner"] == "ring_seed"
                           else baseline[int(t["licketyfit_event_index"])])
                    x.append(scale * float(t[field]))
                    y.append(fit[key])
                ax.scatter(x, y, s=22, alpha=.75, marker=("o", "^")[j], label=cohort)
            ref = identity or (min(float(t[field])*scale for t in truth.values()),
                               max(float(t[field])*scale for t in truth.values()))
            ax.plot(ref, ref, "k--", lw=1)
            ax.set(xlabel=f"True {label}", ylabel=f"Fitted {label}",
                   title=("Blind fit" if not k else "Lower-NLL pick") + " | " + label)
        common = (min(ax.get_ylim()[0] for ax in panels[:, col]), max(ax.get_ylim()[1] for ax in panels[:, col]))
        for ax in panels[:, col]:
            ax.set_ylim(common)
    panels[0, 0].legend()
    fig.suptitle("Same 50 trigger-window pion events | truth labels used for evaluation only")
    fig.savefig(a.output, dpi=155)


if __name__ == "__main__":
    main()
