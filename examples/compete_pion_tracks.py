"""Challenge the blind pion fit with a ring-seeded fit of the same full digit set."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from licketyfit_fast.wcte import WCTEFitter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skim", type=Path)
    p.add_argument("blind", type=Path)
    p.add_argument("assignments", type=Path)
    p.add_argument("ring_fit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--entries", type=int, nargs="+")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose an unused output filename")
    blind, ring = (json.loads(path.read_text()) for path in (args.blind, args.ring_fit))
    settings = blind["run"]["settings"]
    if (settings != ring["run"]["settings"] or settings["particle"] != "pion"
            or not blind["run"]["source"]["cds"] or not ring["run"]["source"]["cds"]
            or blind["run"]["truth_used_for_fit"] or ring["run"]["truth_used_for_fit"]
            or Path(blind["run"]["source"]["file"]).resolve() != args.skim.resolve()):
        p.error("Expected matching blind CDS pion fits and original skim")
    from licketyfit_fast.paths import configure
    configure("wcte", Path.home() / ".cache/licketyfit-fast/wcte/wcte/0")
    from licketyfit.io.hits import load_observations
    from licketyfit_fast.runtime_wcte.hypothesis import fit
    from licketyfit_fast.runtime_wcte.options import FitOptions
    options = FitOptions.from_dict({k: settings[k] for k in
                                    ("particle", "seeding", "interaction", "likelihood", "fixed", "processes", "cosmic")})
    pulses = load_observations(args.skim)
    baseline, subset = ({r["index"]: r for r in d["events"]} for d in (blind, ring))
    rows = []
    with WCTEFitter(options=options, absolute_yield=settings["absolute_yield"],
                    mpmt_efficiency=settings["mpmt_efficiency"]) as runner:
        native = runner.engine.native
        for a in json.loads(args.assignments.read_text()):
            if args.entries and a["original_entry"] not in args.entries:
                continue
            row = {"original_entry": a["original_entry"], "ring_status": a["status"], "winner": "blind"}
            b = baseline[a["source_skim_entry"]]
            r = subset.get(a.get("refit_skim_entry"), {})
            if b["status"] == "complete" and r.get("status") == "complete":
                try:
                    rf = r["fit"]
                    x = rf["estimates"]
                    seed = dict(vertex=[x[k+"0"] for k in "xyz"], direction=[x["c"+k] for k in "xyz"],
                                range=rf["track"]["full_range_mm"], t0=x["t0"])
                    hit = pulses[a["source_skim_entry"]]
                    prepared = runner.prepare(hit.pmt_id, hit.charge_pe, hit.time_ns)
                    with native.arithmetic():
                        challenger = fit(native, *prepared, options, track_seed=seed)
                    score = float(challenger["posterior_nll"])
                    original = float(b["fit"]["quality"]["posterior_nll"])
                    row.update(blind_nll=original, challenger_nll=score, delta_nll=score-original,
                               challenger_estimates=challenger["estimates"])
                    if score < original:
                        row["winner"] = "ring_seed"
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    row["error"] = str(exc)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "challenger_estimates"}), flush=True)
    with args.output.open("x") as handle:
        json.dump(rows, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
