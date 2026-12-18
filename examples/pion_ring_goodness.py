"""Exploratory on/off-cone charge and timing checks for saved WCTE pion tracks.

Compact exports omit the optimizer's curved state. Rebuild a straight
prediction at the saved vertex, axis, range and clock; do not refit.
These are descriptive diagnostics, not reduced chi-square or p-values.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from licketyfit_fast.paths import configure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("skim", "blind", "competition", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--band-deg", type=float, default=10.)
    a = p.parse_args()
    if not 0 < a.band_deg < 90 or a.output.exists():
        p.error("Use a positive band below 90 degrees and a new output filename")
    configure("wcte", Path.home() / ".cache/licketyfit-fast/wcte/wcte/0")
    import numpy as np
    from licketyfit.inference.curved_evaluator import CurvedEvaluator
    from licketyfit.io.hits import load_observations
    from licketyfit.readout.event_response import EventResponse, ObservedResponse
    from licketyfit.trajectory.direction import TangentDirectionChart
    from licketyfit_fast.runtime_wcte.hypothesis import prediction_at
    from licketyfit_fast.runtime_wcte.options import FitOptions
    from licketyfit_fast.wcte import WCTEFitter

    b, comp = (json.loads(path.read_text()) for path in (a.blind, a.competition))
    settings = b["run"]["settings"]
    if (b["run"]["truth_used_for_fit"] or not b["run"]["source"]["cds"]
            or settings["particle"] != "pion" or settings["interaction"] != "full_length"
            or Path(b["run"]["source"]["file"]).resolve() != a.skim.resolve()):
        p.error("Expected the matching blind CDS full-length pion run")
    options = FitOptions.from_dict({k: settings[k] for k in
                                    ("particle", "seeding", "interaction", "likelihood", "fixed", "processes", "cosmic")})
    pulses = load_observations(a.skim)
    if len(comp) != len(pulses) or len({r["original_entry"] for r in comp}) != len(comp):
        p.error("Expected one competition row per skim slot, in original skim order")
    rows = []
    with WCTEFitter(options=options, absolute_yield=settings["absolute_yield"],
                    mpmt_efficiency=settings["mpmt_efficiency"]) as runner:
        native = runner.engine.native
        optics = native.optics
        positions = optics.layout.position_mm
        limits = (0., float(optics.material.visible_range_mm[-1]))
        for event in b["events"]:
            i = event["index"]
            c = comp[i]
            hit = pulses[i]
            q, times, bounds = runner.prepare(hit.pmt_id, hit.charge_pe, hit.time_ns)
            fit = event["fit"]
            tracks = {"blind": (fit["estimates"], fit["track"]["full_range_mm"])}
            if "challenger_estimates" in c:
                e = c["challenger_estimates"]
                tracks["ring_seed"] = e, e["full_range"]
            for name, (e, length) in tracks.items():
                row = dict(original_entry=c["original_entry"], candidate=name, winner=c["winner"])
                try:
                    vertex = np.array([e[k+"0"] for k in "xyz"])
                    axis = np.array([e["c"+k] for k in "xyz"])
                    axis /= np.linalg.norm(axis)
                    beta = np.sqrt(1 - (139.57039 / (139.57039 + e["initial_kinetic_energy_mev"]))**2)
                    if beta * 1.333 <= 1:
                        raise ValueError("Below threshold")
                    opening = np.degrees(np.arccos(1 / (1.333 * beta)))
                    rays = positions - vertex
                    radial = np.degrees(np.arccos(np.clip(rays @ axis / np.linalg.norm(rays, axis=1), -1, 1)))
                    on = abs(radial - opening) <= a.band_deg
                    with native.arithmetic():
                        response = EventResponse(q, times, bounds, native.profile.response, native.compiler)
                        evaluator = CurvedEvaluator(optics, response, TangentDirectionChart.from_direction(axis),
                                                    native.derivatives, range_limits=limits,
                                                    time_limits=native.time_limits, angular_order=2)
                        state = np.r_[vertex, 0., 0., length, e["t0"], np.zeros(2 * optics.paths.modes)]
                        prediction = prediction_at(evaluator, state, 7)
                        if prediction is None:
                            raise ValueError("Invalid straight replay")
                        observed_tube = (q > 0) & np.isfinite(times)
                        for group, mask in (("on_ring", on), ("off_ring", ~on)):
                            charge = ObservedResponse(q[mask], times[mask], bounds,
                                                      native.profile.response, native.compiler)
                            timing = EventResponse(q, np.where(mask, times, np.nan), bounds,
                                                   native.profile.response, native.compiler)
                            expected = prediction.expected_pe[mask]
                            n_timed = int(np.count_nonzero(mask & observed_tube))
                            row[group] = dict(
                                tubes=int(mask.sum()), hit_tubes=int(np.count_nonzero(q[mask])),
                                timed_tubes=n_timed, observed_charge_sum=float(q[mask].sum()),
                                predicted_mean_pe_sum=float(expected.sum()),
                                charge_nll=charge.charge_nll(expected) if mask.any() else None,
                                timing_nll=timing.timing_nll(prediction.arrivals, time_shift=e["t0"]) if n_timed else None,
                            )
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    row["error"] = str(exc)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
    with a.output.open("x") as handle:
        json.dump(dict(model="straight replay of compact fit", band_deg=a.band_deg, events=rows),
                  handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
