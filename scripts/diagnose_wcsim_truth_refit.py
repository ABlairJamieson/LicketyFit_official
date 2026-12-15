#!/usr/bin/env python3
"""Score saved and truth pion tracks using the production straight-track objective."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import pickle


def straight_replay(saved, slot, skim_entry, make_objective):
    details = saved.get('results')
    if details is None:
        return {'status': 'missing_details', 'matches': None,
                'message': 'Save the fit with SAVE_DETAILED_EVENT_RESULTS = True.'}
    if len(details) != len(saved['source_event_index']):
        raise ValueError('Detailed results do not align with saved fit rows')
    detail = details[slot]
    if int(detail.get('source_event_index', skim_entry)) != skim_entry:
        raise ValueError(f'Detailed result does not match skim entry {skim_entry}')
    values = detail.get('straight_fit_values')
    stored = detail.get('straight_fit_fval')
    if values is None or stored is None:
        return {'status': 'missing_straight_fit', 'matches': None,
                'final_score_definition': detail.get('fval_definition')}
    track = {key: float(values[key]) for key in ('x0', 'y0', 'z0', 'cx', 'cy', 'cz', 'length', 't0')}
    stored = float(stored)
    if not all(math.isfinite(x) for x in (*track.values(), stored)):
        return {'status': 'nonfinite_saved_straight_fit', 'matches': None}
    parameters, _, objective = make_objective(track)
    replay = float(objective(parameters))
    return dict(status='scored' if math.isfinite(replay) else 'nonfinite_replay',
                track=track, stored_nll=stored,
                replayed_nll=replay if math.isfinite(replay) else None,
                replay_minus_stored_nll=replay - stored if math.isfinite(replay) else None,
                matches=math.isfinite(replay) and abs(replay - stored) <= 0.01,
                final_score_definition=detail.get('fval_definition'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fits', type=Path, help='Trusted saved LicketyFit dictionary')
    p.add_argument('topology', type=Path, help='event_topology.csv beside the 20 ns skim')
    p.add_argument('--entries', type=int, nargs='+', default=[31, 41], help='Original NPZ entries')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--truth-y-offset-mm', type=float, default=424.763,
                   help='WCSim truth to WCTE fit translation (use 0 for unshifted geometry)')
    args = p.parse_args()
    if args.output.exists():
        p.error(f'Output already exists: {args.output}; choose a new output filename.')
    with args.fits.open('rb') as handle:
        saved = pickle.load(handle)
    with args.topology.open(newline='', encoding='utf-8') as handle:
        rows = {int(r['event_index']): r for r in csv.DictReader(handle) if r['sample'] == 'pi+'}
    width = json.loads(args.topology.with_name('summary.json').read_text())['prompt_window_ns']
    if float(width) != 20:
        p.error('Expected topology for the 20 ns skim')
    skim = args.topology.with_name('licketyfit_pi_plus.npz').resolve()
    if Path(saved['metadata']['input_file']).resolve() != skim:
        p.error('Saved fits must come from the skim adjacent to the topology CSV')
    slots = {int(index): i for i, index in enumerate(saved['source_event_index'])}

    import run_wcsim

    os.environ.update(run_wcsim.build_environment())
    import batch_fit_driver as d

    if not hasattr(d, 'make_objective') or d.FIT_MODE != 'full_length' or d.LIKELIHOOD_MODE != 'charge_time':
        p.error('Configure run_wcsim.py as for the original general/full_length charge_time run')
    if Path(d.INPUT_FILE).resolve() != skim:
        p.error('Set the input in run_wcsim.py to the same 20 ns skim')
    d.initialize()
    if set(d.FIXED_PARAMS) - {'t0'} or d.FIXED_DIRECTION is not None:
        p.error('This diagnostic requires a free vertex, direction and length')
    raw = d.read_sim_data(d.INPUT_FILE, fields=d.FIT_FIELDS)
    results = []
    for entry in args.entries:
        row = rows[entry]
        idx = int(row['licketyfit_event_index'])
        i = slots[idx]
        pes, times, lo, hi = d.prepare_event_observables(raw, idx)
        d.PMT_MODEL.first_arrival_prompt_min_ns = lo
        d.PMT_MODEL.first_arrival_prompt_max_ns = hi
        fit = {f'{axis}0': float(saved[axis][i]) for axis in 'xyz'}
        fit.update({f'c{axis}': float(saved[f'c{axis}'][i]) for axis in 'xyz'})
        fit.update(length=float(saved['length'][i]), t0=float(saved['t'][i]))
        truth = {f'{axis}0': 10 * float(row[f'truth_vertex_{axis}_cm']) for axis in 'xyz'}
        truth['y0'] += args.truth_y_offset_mm
        cz = float(row['truth_direction_z'])
        phi = math.radians(float(row['truth_phi_deg']))
        transverse = math.sqrt(max(0., 1. - cz * cz))
        truth.update(cx=transverse * math.cos(phi), cy=transverse * math.sin(phi), cz=cz,
                     length=float(d.RANGE_LOOKUP.energy_to_range_mm(float(row['pion_kinetic_energy_mev']))),
                     t0=fit['t0'])

        def objective(seed):
            values, chart = d.seed_values_and_chart_for_fit(seed)
            return values, chart, d.make_objective(pes, times, chart, d.LIKELIHOOD_MODE)

        def profile(obj, values):
            if 't0' in d.FIXED_PARAMS:
                values = dict(values, t0=d.FIXED_PARAMS['t0'])
                return values, float(obj(values))
            prof = d.profile_t0(obj, values, limits=d.T0_LIMITS,
                                coarse_step_ns=d.T0_PROFILE_COARSE_STEP_NS,
                                refine_levels=d.T0_PROFILE_REFINE_LEVELS,
                                refine_factor=d.T0_PROFILE_REFINE_FACTOR)
            return dict(prof.values), float(prof.fval)

        sv, _, so = objective(fit)
        replay = float(so(sv))
        stored = float(saved['est_fcn'][i])
        straight = straight_replay(saved, i, idx, objective)
        sp, sn = profile(so, sv)
        tv, chart, to = objective(truth)
        tp, tn = profile(to, tv)
        if not math.isfinite(tn):
            raise RuntimeError(f'Entry {entry}: truth objective is nonfinite; check geometry and range')
        refit = d.track_aligned_block_optimize(
            to, tp, fixed_params=d.FIXED_PARAMS, sweeps=d.JOINT_EXACT_SWEEPS,
            initial_steps=d.EXACT_STEPS, length_limits=d.track_length_limits(),
            full_cross_sweeps=d.JOINT_FULL_CROSS_SWEEPS)
        rv, rn = profile(to, refit.values)
        result = dict(original_entry=entry, skim_entry=idx, driver_prompt_ns=[lo, hi],
                      straight_fit_replay=straight,
                      stored_nll=stored, replayed_saved_nll=replay,
                      saved_replay_matches=math.isclose(stored, replay, rel_tol=0., abs_tol=0.01),
                      saved_profiled_nll=sn, truth_profiled_nll=tn, truth_seeded_refit_nll=rn,
                      saved_track=fit, truth_track=truth,
                      saved_profiled_t0_ns=float(sp['t0']), truth_profiled_t0_ns=float(tp['t0']),
                      refit_parameters={k: float(v) for k, v in rv.items()},
                      refit_direction=[float(x) for x in chart.direction(rv['dir_u'], rv['dir_v'])])
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2)


if __name__ == '__main__':
    main()
