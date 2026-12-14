#!/usr/bin/env python3
"""Compare existing WCSim fits before and after an exactly-one-charged-pion cut."""

import argparse
import csv
import json
from pathlib import Path

def read_rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('postfit', type=Path, help='postfit_events.csv')
    parser.add_argument('truth', type=Path, help='event_topologies.csv from study_truth_topologies.py')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    settings = json.loads(args.postfit.with_name('summary.json').read_text(encoding='utf-8'))
    rows = read_rows(args.postfit)
    truth_rows = read_rows(args.truth)
    truth = {int(r['event_index']): r for r in truth_rows}
    if len(truth) != len(truth_rows):
        parser.error('Truth table contains duplicate entries; use a single original NPZ.')
    if {Path(r['input_file']).name for r in rows} != {Path(r['input_file']).name for r in truth_rows}:
        parser.error('Post-fit and truth tables must refer to the same single original NPZ.')
    baseline, one_pion = [], []
    for row in rows:
        if row['pass_cuts'] != 'True':
            continue
        row['pass_cuts'] = True
        row['fit_accepted'] = row['fit_accepted'] == 'True'
        index = int(row['event_index'])
        if index not in truth:
            parser.error(f'Missing truth for original entry {index}.')
        baseline.append(row)
        if int(truth[index]['primary_pid']) == 211 and int(truth[index]['n_charged_pion_tracks']) == 1:
            one_pion.append(row)

    counts = {}
    for label, subset in [('baseline', baseline), ('one_charged_pion', one_pion)]:
        accepted = sum(r['fit_accepted'] for r in subset)
        counts[label] = dict(events=len(subset), accepted=accepted,
                             acceptance=accepted / len(subset) if subset else None)
        if subset:
            from analyze_wcsim_postfit import plot_selected_truth

            out = args.output_dir / label
            out.mkdir(parents=True, exist_ok=True)
            plot_selected_truth(subset, out, settings['charge_max_exclusive'],
                                settings['prompt_window_ns'], settings['min_prompt_pmts'],
                                settings.get('pion_ke_min_exclusive_mev'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = json.dumps(counts, indent=2)
    (args.output_dir / 'summary.json').write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
