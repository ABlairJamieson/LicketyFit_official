"""Select CRACK's incoming-pion hits from a digit-only WCTE trigger skim."""

import argparse
import json
from pathlib import Path

import numpy as np
from wcte_duet import fit_hits, save_result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skim", type=Path, help="Trusted digit-only WCSim NPZ")
    p.add_argument("entry_map", type=Path, help="Original entries in skim order")
    p.add_argument("output", type=Path)
    p.add_argument("--entries", nargs="+", type=int)
    args = p.parse_args()
    entries = json.loads(args.entry_map.read_text())
    requested = args.entries or entries
    if len(set(entries)) != len(entries) or len(set(requested)) != len(requested) or not set(requested) <= set(entries):
        p.error("Entry IDs must be unique and present in the skim map")
    keys = ("digi_hit_pmt", "digi_hit_charge", "digi_hit_time")
    with np.load(args.skim, allow_pickle=True) as data:
        columns = [data[k] for k in keys]
    if any(len(c) != len(entries) for c in columns):
        p.error("Skim and entry map lengths differ")
    args.output.mkdir(parents=True, exist_ok=False)
    records, selected = [], []
    for entry in requested:
        slot = entries.index(entry)
        ids, charge, times = [np.asarray(c[slot], dtype=d) for c, d in zip(columns, (int, float, float))]
        row = dict(original_entry=entry, source_skim_entry=slot)
        try:
            result = fit_hits(ids, charge, times, detector="simulation", incoming_particle="pion",
                              pmt_id_space="wcsim", prompt_window_ns=(0., 20.), event_id=entry)
            save_result(args.output / f"entry_{entry:04d}.fit.npz", result)
            beam = int(result.hadronic.beam_column or 0)
            row.update(mixed_rings=int(result.mixed.count), hadronic_rings=int(result.hadronic.count),
                       beam_column=beam, status="no_incoming_ring")
            if beam:
                hits = result.hits(beam, view="hadronic")
                indices = np.asarray(hits.input_indices, dtype=int)
                # A conservative hard assignment: retain measured digit charge
                # and time only when the beam ring owns a majority of the pulse.
                keep = indices[np.asarray(hits.charges_pe) > 0.5 * charge[indices]]
                row.update(retained_pmts=int(np.unique(ids[keep]).size), retained_pe=float(charge[keep].sum()),
                           status="too_few_assigned_pmts")
                if row["retained_pmts"] >= 15:
                    row.update(status="selected", refit_skim_entry=len(selected))
                    selected.append((ids[keep], charge[keep], times[keep]))
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        records.append(row)
        print(json.dumps(row), flush=True)
    (args.output / "assignments.json").write_text(json.dumps(records, indent=2))
    if selected:
        data = {k: np.empty(len(selected), dtype=object) for k in keys}
        for i, pulses in enumerate(selected):
            for k, values in zip(keys, pulses):
                data[k][i] = values
        np.savez_compressed(args.output / "ring_hits.npz", **data)
        (args.output / "original_entries.json").write_text(json.dumps([
            r["original_entry"] for r in records if r["status"] == "selected"]))


if __name__ == "__main__":
    main()
