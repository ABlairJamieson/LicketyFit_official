#!/usr/bin/env python3
"""Compare existing fits before and after an exactly-one-above-threshold pion cut."""

import argparse
import csv
import json
import random
from pathlib import Path

def read_rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('postfit', type=Path, help='postfit_events.csv')
    parser.add_argument('truth', type=Path, help='pion_light_events.csv from study_pion_light_truth.py')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--prompt-truth', type=Path, help='pion_light_prompt_events.csv from the matching prompt study')
    args = parser.parse_args()
    settings = json.loads(args.postfit.with_name('summary.json').read_text(encoding='utf-8'))
    rows = read_rows(args.postfit)
    truth_rows = read_rows(args.truth)
    truth = {int(r['event_index']): r for r in truth_rows}
    if len(truth) != len(truth_rows):
        parser.error('Truth table contains duplicate entries; use a single original NPZ.')
    truth_settings = json.loads(args.truth.with_name('summary.json').read_text(encoding='utf-8'))
    if {Path(r['input_file']).name for r in rows} != {Path(truth_settings['source']).name}:
        parser.error('Post-fit and truth tables must refer to the same single original NPZ.')
    if not truth_rows or 'pion_above_threshold' not in truth_rows[0]:
        parser.error('Use pion_light_events.csv from the all-times pion light truth study.')
    eligible = {index for index, row in truth.items() if int(row['pion_above_threshold']) == 1}
    prompt = {}
    if args.prompt_truth:
        prompt_rows = read_rows(args.prompt_truth)
        prompt = {int(r['event_index']): r['primary_pion_majority'] == 'True' for r in prompt_rows}
        if len(prompt) != len(prompt_rows):
            parser.error('Prompt truth table contains duplicate entries.')
    baseline, one_pion, majority, both = [], [], [], []
    for row in rows:
        if row['pass_cuts'] != 'True':
            continue
        row['pass_cuts'] = True
        row['fit_accepted'] = row['fit_accepted'] == 'True'
        index = int(row['event_index'])
        if index not in truth:
            parser.error(f'Missing truth for original entry {index}.')
        baseline.append(row)
        if index in eligible:
            one_pion.append(row)
        if args.prompt_truth:
            if index not in prompt:
                parser.error(f'Missing prompt truth for original entry {index}.')
            if prompt[index]:
                majority.append(row)
                if index in eligible:
                    both.append(row)

    counts = dict(truth_events=len(truth), truth_exactly_one_above_threshold=len(eligible))
    samples = [('baseline', baseline), ('one_pion_above_threshold', one_pion)]
    if args.prompt_truth:
        counts.update(prompt_truth_events=len(prompt), prompt_truth_primary_majority=sum(prompt.values()))
        samples.extend([('prompt_primary_majority', majority), ('one_pion_and_prompt_primary_majority', both)])
    for label, subset in samples:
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
    display_sample = majority if args.prompt_truth else one_pion
    accepted_entries = sorted({int(row['event_index']) for row in display_sample if row['fit_accepted']})
    display_entries = sorted(random.Random(42).sample(accepted_entries, min(20, len(accepted_entries))))
    (args.output_dir / 'display_entries.txt').write_text(
        ''.join(f'{entry}\n' for entry in display_entries), encoding='utf-8')
    report = json.dumps(counts, indent=2)
    (args.output_dir / 'summary.json').write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
