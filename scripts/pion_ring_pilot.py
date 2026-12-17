#!/usr/bin/env python3
"""Prepare, fit, or review a charge-selected WCSim pion-ring pilot."""

import argparse
import csv
import html
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(HERE / script), *map(str, args)], check=True)


def prepare(args):
    import numpy as np

    if args.ke_min is not None and args.ke_max is not None and args.ke_min > args.ke_max:
        raise SystemExit("--ke-min cannot exceed --ke-max")
    if not args.npz.is_file():
        raise SystemExit(f"Cannot find input NPZ: {args.npz}")
    out = args.directory
    out.mkdir(parents=True, exist_ok=False)
    pool = out / "candidate_pool"
    run("study_wcsim_pion_gamma.py", "--pi-plus", args.npz.resolve(),
        "--vertex-cm", *args.vertex_cm, "--geofile", args.geofile, "--charge-max", 500,
        "--prompt-ns", 20, "--max-events-per-file", args.max_events,
        "--export-licketyfit-input", "--output-dir", pool)
    eligible = [r for r in read_csv(pool / "event_topology.csv")
                if r["status"] == "prompt" and 100 <= float(r["total_charge"]) < 500]
    if args.ke_min is not None or args.ke_max is not None:
        lo = args.ke_min if args.ke_min is not None else -np.inf
        hi = args.ke_max if args.ke_max is not None else np.inf
        eligible = [r for r in eligible if r.get("pion_kinetic_energy_mev")
                    and lo <= float(r["pion_kinetic_energy_mev"]) <= hi]
    if len(eligible) < 50:
        raise SystemExit(f"Only {len(eligible)} eligible events; increase --max-events or use a larger input.")
    selected = sorted(random.Random(args.seed).sample(eligible, 50), key=lambda r: int(r["event_index"]))
    indices = [int(r["licketyfit_event_index"]) for r in selected]
    with np.load(pool / "licketyfit_pi_plus.npz", allow_pickle=True) as source:
        np.savez_compressed(out / "licketyfit_pi_plus.npz", **{k: source[k][indices] for k in source.files})
    for i, row in enumerate(selected):
        row["licketyfit_event_index"] = i
    write_csv(out / "event_topology.csv", selected)
    (out / "summary.json").write_text(json.dumps(dict(prompt_window_ns=20, eligible=len(eligible),
                                                       selected=50, random_seed=args.seed,
                                                       truth_ke_min_mev=args.ke_min,
                                                       truth_ke_max_mev=args.ke_max), indent=2))
    print(f"Selected 50 of {len(eligible)} eligible events in {out}")


def fit(args):
    import run_wcsim as launcher

    out = args.directory.resolve()
    filename = "blind_broad.dict" if args.broad_seeds else "blind.dict"
    targets = []
    if args.hit_seeds:
        if args.broad_seeds:
            raise SystemExit("Use --hit-seeds without --broad-seeds for this comparison.")
        rows = read_csv(out / "event_topology.csv")
        indices = {int(row["event_index"]): int(row["licketyfit_event_index"]) for row in rows}
        missing = sorted(set(args.hit_seeds) - indices.keys())
        if missing:
            raise SystemExit(f"Original entries not in pilot skim: {missing}")
        targets = sorted({indices[entry] for entry in args.hit_seeds})
        filename = "hit_seed_comparison_v2.dict"
    if args.output_name:
        if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".dict"):
            raise SystemExit("--output-name must be a .dict filename inside the pilot directory.")
        filename = args.output_name
    if (out / filename).exists():
        raise SystemExit(f"{filename} already exists; preserve it before running again.")
    launcher.INPUT_FILE = str(out / "licketyfit_pi_plus.npz")
    launcher.OUTPUT_FILE = str(out / filename)
    launcher.EVENT_START_INDEX, launcher.N_EVENTS = 0, 50
    launcher.FIT_PARTICLE = "pion"
    launcher.SEEDING_MODE = "general"
    launcher.INTERACTION_MODE = "full_length"
    launcher.LIKELIHOOD_MODE = "charge_time"
    launcher.USE_TRUTH_ROOT = False
    launcher.FIXED_PARAMETERS = {}
    # Do not pass replay/truth diagnostic overrides from earlier studies.
    import os
    for key in tuple(os.environ):
        if key.startswith(("WCSIM_STRAIGHT_", "WCSIM_HIT_SEED_")):
            del os.environ[key]
    launcher.EXTRA_DRIVER_ENV = {k: v for k, v in launcher.EXTRA_DRIVER_ENV.items()
                                 if not k.startswith(("WCSIM_STRAIGHT_", "WCSIM_HIT_SEED_"))}
    if targets:
        launcher.EVENT_START_INDEX = targets[0]
        launcher.N_EVENTS = targets[-1] - targets[0] + 1
        launcher.SAVE_DETAILED_EVENT_RESULTS = True
        launcher.EXTRA_DRIVER_ENV.update(
            WCSIM_STRAIGHT_REPLAY_ENTRIES=",".join(map(str, targets)),
            WCSIM_HIT_SEED_CHALLENGERS=True,
            WCSIM_HIT_SEED_ALL_PROMPT_ONLY=args.all_prompt_only,
        )
        print(f"Hit-seed comparison for original entries {args.hit_seeds} (skim {targets})", flush=True)
    if args.broad_seeds:
        launcher.EXTRA_DRIVER_ENV.update(
            WCTE_INCLUDE_DETECTOR_GLOBAL=True,
            WCTE_GLOBAL_DIRECTION_FIBONACCI=32,
            WCTE_GLOBAL_PROXY_CANDIDATES=16,
            WCTE_GLOBAL_CHALLENGE_CANDIDATES=8,
        )
    sys.argv = [str(HERE / "run_wcsim.py"), "--verbose"]
    launcher.main()


def review(args):
    import numpy as np
    from analyze_wcsim_postfit import join_results, plot
    from display_pion_skim import WCTE_Y_OFFSET_MM

    pilot = args.directory
    out = pilot / ("review_broad" if args.broad_seeds else "review_baseline")
    filename = "blind_broad.dict" if args.broad_seeds else "blind.dict"
    with (pilot / filename).open("rb") as handle:
        fits = pickle.load(handle)
    if Path(fits["metadata"]["input_file"]).resolve() != (pilot / "licketyfit_pi_plus.npz").resolve():
        raise SystemExit("Fit input does not match this pilot skim.")
    rows = join_results(fits, read_csv(pilot / "event_topology.csv"), charge_max=500, skim_sample="pi+")
    rows.sort(key=lambda r: int(r["fit_input_event_index"]))
    if [int(r["fit_input_event_index"]) for r in rows] != list(range(50)):
        raise SystemExit("Expected completed results for all 50 skim entries.")
    for r in rows:
        r.update(direction_error_deg="", vertex_error_mm="")
        if not r["fit_accepted"]:
            continue
        try:
            vertex = 10 * np.array([float(r[f"truth_vertex_{a}_cm"]) for a in "xyz"])
            if args.fit_frame == "wcte":
                vertex[1] += WCTE_Y_OFFSET_MM
            fv = np.array([float(r[f"fit_{a}"]) for a in "xyz"])
            direction = np.array([float(r[f"fit_c{a}"]) for a in "xyz"])
            z = float(r["truth_direction_z"])
            phi = np.deg2rad(float(r["truth_phi_deg"]))
        except (KeyError, ValueError, TypeError):
            continue
        transverse = np.sqrt(max(0, 1 - z*z))
        truth = np.array([transverse*np.cos(phi), transverse*np.sin(phi), z])
        if np.isfinite([*vertex, *fv]).all():
            r["vertex_error_mm"] = float(np.linalg.norm(fv - vertex))
        norm = np.linalg.norm(direction)
        if np.isfinite(norm) and norm > 0 and np.isfinite(truth).all():
            r["direction_error_deg"] = float(np.rad2deg(np.arccos(np.clip(direction @ truth / norm, -1, 1))))
    table = out / "postfit_events.csv"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(table, rows)
    plot(rows, out)
    summary = dict(events=len(rows), accepted=sum(r["fit_accepted"] for r in rows))
    for key in ("vertex_error_mm", "direction_error_deg"):
        values = [r[key] for r in rows if r[key] != ""]
        summary[key] = dict(n=len(values), median=float(np.median(values)) if values else None,
                            p68=float(np.percentile(values, 68)) if values else None)
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=2))
    run("display_pion_skim.py", pilot / "licketyfit_pi_plus.npz", table,
        "--skim-entry", *range(50), "--cone-overlay", "--fit-frame", args.fit_frame,
        "--output-dir", out / "displays")
    pages = []
    for i, r in enumerate(rows):
        status = "accepted" if r["fit_accepted"] else "rejected"
        caption = (f"{i+1}/50 | original entry {r['event_index']} | {float(r['total_charge']):.1f} PE | "
                   f"{status} | direction error: {r['direction_error_deg'] or '—'} deg | "
                   f"vertex error: {r['vertex_error_mm'] or '—'} mm")
        pages.append(f'<section hidden><h2>{html.escape(caption)}</h2>'
                     f'<img loading="lazy" src="displays/pion_skim_{i:04d}_wcte_cones.png" alt="WCTE cone display"></section>')
    (out / "flipbook.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>WCTE pion pilot</title>'
        '<style>body{background:#141414;color:#eee;font:16px system-ui;text-align:center}'
        'img{max-width:95vw;max-height:82vh;object-fit:contain}h2{font-size:1rem}</style>'
        '<h1>20 ns charged-pion pilot</h1><button onclick="show(i-1)">Previous</button> '
        '<button onclick="show(i+1)">Next</button>' + "".join(pages) +
        '<script>let i=0,p=[...document.querySelectorAll("section")];'
        'function show(j){p[i].hidden=true;i=Math.max(0,Math.min(p.length-1,j));p[i].hidden=false}'
        'onkeydown=e=>{if(e.key==="ArrowLeft")show(i-1);if(e.key==="ArrowRight")show(i+1)};show(0)</script>',
        encoding="utf-8")
    print(json.dumps(summary, indent=2))


def compare_hit_seeds(args):
    import numpy as np
    from display_pion_skim import WCTE_Y_OFFSET_MM

    pilot = args.directory
    with (pilot / args.fits).open("rb") as handle:
        saved = pickle.load(handle)
    if Path(saved["metadata"]["input_file"]).resolve() != (pilot / "licketyfit_pi_plus.npz").resolve():
        raise SystemExit("Fit input does not match this pilot skim.")
    results = dict(zip(saved["source_event_index"], saved.get("results", ()), strict=True))
    rows = {int(r["event_index"]): r for r in read_csv(pilot / "event_topology.csv")}
    paired = []
    for entry in args.entries:
        row = rows.get(entry)
        fit = results.get(int(row["licketyfit_event_index"]), {}) if row else {}
        trial = fit.get("straight_fit_hit_seed_challengers") or {}
        print(f"\nOriginal entry {entry}")
        if not trial or trial.get("error"):
            print(trial.get("error", "No saved comparison for this entry"))
            continue
        vertex = 10 * np.array([float(row[f"truth_vertex_{a}_cm"]) for a in "xyz"])
        if args.fit_frame == "wcte":
            vertex[1] += WCTE_Y_OFFSET_MM
        z = float(row["truth_direction_z"])
        phi = np.deg2rad(float(row["truth_phi_deg"]))
        r = np.sqrt(max(0., 1. - z*z))
        truth = np.array([r*np.cos(phi), r*np.sin(phi), z])
        blind = fit["straight_fit_values"]
        tracks = {"blind": dict(nll=fit["straight_fit_fval"], parameters=blind,
                               direction=[blind[f"c{a}"] for a in "xyz"]), **trial["fits"]}
        metrics = {}
        print(f"{'seed':12} {'NLL':>10} {'direction error':>17} {'vertex error':>15}")
        for name, track in tracks.items():
            if track.get("nll") is None:
                print(f"{name:12} {track.get('error', 'No finite score')}")
                continue
            direction = np.asarray(track["direction"])
            angle = np.rad2deg(np.arccos(np.clip(direction @ truth / np.linalg.norm(direction), -1, 1)))
            distance = np.linalg.norm(np.array([track["parameters"][f"{a}0"] for a in "xyz"]) - vertex)
            metrics[name] = dict(nll=float(track["nll"]), direction_deg=float(angle), vertex_mm=float(distance))
            print(f"{name:12} {track['nll']:10.2f} {angle:13.1f} deg {distance:12.1f} mm")
        if {"blind", "all_prompt"} <= metrics.keys() and all(
            np.isfinite(list(metrics[name].values())).all() for name in ("blind", "all_prompt")
        ):
            pair = {"original_entry": entry}
            for key in metrics["blind"]:
                pair[f"blind_{key}"] = metrics["blind"][key]
                pair[f"all_prompt_{key}"] = metrics["all_prompt"][key]
                pair[f"delta_{key}"] = metrics["all_prompt"][key] - metrics["blind"][key]
            paired.append(pair)
    if args.summary:
        report = dict(requested=len(args.entries), paired=len(paired), missing=len(args.entries)-len(paired))
        for key in ("nll", "direction_deg", "vertex_mm"):
            delta = [r[f"delta_{key}"] for r in paired]
            report[key] = dict(improved=sum(d < 0 for d in delta), median_delta=float(np.median(delta)) if delta else None)
        report["both_truth_errors_improved"] = sum(
            r["delta_direction_deg"] < 0 and r["delta_vertex_mm"] < 0 for r in paired
        )
        print(json.dumps(report, indent=2))
        (pilot / "all_prompt_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if paired:
            write_csv(pilot / "all_prompt_pairs.csv", paired)
        if len(paired) != len(args.entries):
            raise SystemExit("Incomplete paired comparison; check the per-event diagnostics above.")


def all_prompt_pilot(args):
    pilot = args.directory
    rows = read_csv(pilot / "event_topology.csv")
    entries = sorted({int(r["event_index"]) for r in rows})
    if len(rows) != 50 or len(entries) != 50:
        raise SystemExit("Expected the original 50-event pilot skim.")
    filename = "hit_seed_all_prompt.dict"
    if not args.summarize_only:
        run(Path(__file__).name, "fit", pilot, "--hit-seeds", *entries,
            "--all-prompt-only", "--output-name", filename)
    compare_hit_seeds(argparse.Namespace(directory=pilot, fits=filename, entries=entries,
                                         fit_frame=args.fit_frame, summary=True))


def seed_flipbook(args):
    import math

    pilot = args.directory
    out = pilot / "seed_flipbook"
    out.mkdir(exist_ok=True)
    with (pilot / "hit_seed_all_prompt.dict").open("rb") as handle:
        saved = pickle.load(handle)
    skim = pilot / "licketyfit_pi_plus.npz"
    if Path(saved["metadata"]["input_file"]).resolve() != skim.resolve():
        raise SystemExit("Fit input does not match this pilot skim.")
    fits = dict(zip(saved["source_event_index"], saved["results"], strict=True))
    rows = sorted(read_csv(pilot / "event_topology.csv"), key=lambda r: int(r["licketyfit_event_index"]))
    if args.entries:
        rows = [r for r in rows if int(r["event_index"]) in args.entries]
        if {int(r["event_index"]) for r in rows} != set(args.entries):
            raise SystemExit("Requested original entry is not in the pilot.")
    if not rows:
        raise SystemExit("No entries to display.")
    metrics = {int(r["original_entry"]): r for r in read_csv(pilot / "all_prompt_pairs.csv")}
    pages = []
    variants = {"blind": [], "all_prompt": []}
    for row in rows:
        idx, original = int(row["licketyfit_event_index"]), int(row["event_index"])
        result = fits[idx]
        blind = result["straight_fit_values"]
        challenger = (result.get("straight_fit_hit_seed_challengers") or {}).get("fits", {}).get("all_prompt", {})
        tracks = {"blind": (blind, [blind.get(f"c{a}") for a in "xyz"], result["straight_fit_fval"]),
                  "all_prompt": (challenger.get("parameters"), challenger.get("direction"), challenger.get("nll"))}
        panels = []
        for name, (params, direction, nll) in tracks.items():
            display = dict(row, fit_input_event_index=idx)
            caption = f"{name}: no finite fit"
            if params and direction is not None and nll is not None and math.isfinite(nll):
                display.update({f"fit_{a}": params[f"{a}0"] for a in "xyz"})
                display.update({f"fit_c{a}": d for a, d in zip("xyz", direction)})
                caption = f"{name}: NLL {nll:.2f}"
                pair = metrics.get(original)
                if pair:
                    caption += f" | {float(pair[name+'_direction_deg']):.1f}° | {float(pair[name+'_vertex_mm']):.0f} mm"
            # Do not reuse the fit energy of a different track. Use the
            # existing truth-KE opening for both fitted-axis overlays.
            if params and direction is not None and nll is not None and math.isfinite(nll):
                display["fit_initial_kinetic_energy_mev"] = row["pion_kinetic_energy_mev"]
            variants[name].append(display)
            panels.append(f'<figure><figcaption>{html.escape(caption)}</figcaption>'
                          f'<img src="{name}/pion_skim_{idx:04d}_wcte_cones.png" loading="lazy" alt="Cone display"></figure>')
        if args.photon_truth:
            panels.append(f'<figure><figcaption>20 ns photon truth by emitter</figcaption>'
                          f'<img src="photons/entry_{original}_photon_composite.png" loading="lazy" alt="Photon truth"></figure>')
        pages.append(f'<section hidden><h2>Original entry {original} | skim {idx}</h2>{"".join(panels)}</section>')
    for name, display_rows in variants.items():
        table = out / f"{name}.csv"
        write_csv(table, display_rows)
        run("display_pion_skim.py", skim, table, "--skim-entry",
            *(r["licketyfit_event_index"] for r in rows), "--cone-overlay",
            "--fit-frame", args.fit_frame, "--output-dir", out / name)
    if args.photon_truth:
        sources = {r["input_file"] for r in rows}
        if len(sources) != 1:
            raise SystemExit("Photon truth requires one original NPZ source.")
        run("display_pion_photon_truth.py", sources.pop(), "--entries", *(r["event_index"] for r in rows),
            "--prompt-csv", pilot / "event_topology.csv", "--truth-time-offset-ns", 0,
            "--composite", "--top-tracks", 5, "--output-dir", out / "photons")
    (out / "flipbook.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Pion seed comparison</title>'
        '<style>body{background:#141414;color:#eee;text-align:center;font:16px system-ui}'
        'figure{display:inline-block;vertical-align:top;width:min(47vw,850px);margin:6px}img{width:100%}</style>'
        '<h1>Blind vs all-prompt</h1><p>Both fitted-axis cones use the truth-KE opening to compare geometry; '
        'they do not show fitted energy. Captions give 3D direction and vertex errors.</p>'
        '<button onclick="show(i-1)">Previous</button> <button onclick="show(i+1)">Next</button>'
        + "".join(pages) + '<script>let i=0,p=[...document.querySelectorAll("section")];'
        'function show(j){p[i].hidden=true;i=Math.max(0,Math.min(p.length-1,j));p[i].hidden=false}'
        'onkeydown=e=>{if(e.key==="ArrowLeft")show(i-1);if(e.key==="ArrowRight")show(i+1)};show(0)</script>',
        encoding="utf-8")
    print(out / "flipbook.html")


def trigger_skim(args):
    import numpy as np

    rows = read_csv(args.directory / "event_topology.csv")
    rows.sort(key=lambda r: int(r["licketyfit_event_index"]))
    entries = [int(r["event_index"]) for r in rows]
    sources = {r["input_file"] for r in rows}
    if len(entries) != 50 or len(set(entries)) != 50 or len(sources) != 1:
        raise SystemExit("Expected 50 distinct original entries from one NPZ.")
    source = sources.pop()
    keys = ("digi_hit_pmt", "digi_hit_charge", "digi_hit_time")
    with np.load(source, allow_pickle=True) as archive:
        columns = {k: archive[k][entries] for k in (*keys, "digi_hit_trigger", "trigger_time")}
    output = {k: np.empty(50, dtype=object) for k in keys}
    for i, row in enumerate(rows):
        pmts, charge, dt = (np.asarray(columns[k][i]).reshape(-1) for k in keys)
        triggers = np.asarray(columns["digi_hit_trigger"][i]).reshape(-1)
        offsets = np.asarray(columns["trigger_time"][i], dtype=float).reshape(-1)
        if not 0 <= args.trigger_index < len(offsets) or not np.isfinite(offsets[args.trigger_index]):
            raise SystemExit(f"Entry {entries[i]} has no valid trigger {args.trigger_index}.")
        if len({len(pmts), len(charge), len(dt), len(triggers)}) != 1:
            raise SystemExit(f"Entry {entries[i]} has inconsistent digits.")
        keep = ((triggers == args.trigger_index) & (dt >= 0) & (dt < 20)
                & np.isfinite(charge) & (charge > 0))
        for key, values in zip(keys, (pmts, charge, dt)):
            output[key][i] = values[keep]
        row.update(licketyfit_event_index=i, status="prompt" if keep.any() else "no_prompt",
                   prompt_anchor="trigger", prompt_trigger_index=args.trigger_index,
                   prompt_start_ns=float(offsets[args.trigger_index]), time_mode="trigger_plus",
                   prompt_digits=int(keep.sum()), prompt_pmts=int(np.unique(pmts[keep]).size),
                   prompt_charge=float(charge[keep].sum()))
    out = args.directory / "trigger_20ns"
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / "licketyfit_pi_plus.npz", **output)
    table = out / "event_topology.csv"
    write_csv(table, rows)
    summary = dict(prompt_window_ns=20, prompt_anchor="trigger", trigger_index=args.trigger_index,
                   selected=50, empty=sum(r["prompt_pmts"] == 0 for r in rows),
                   fewer_than_10_pmts=sum(r["prompt_pmts"] < 10 for r in rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    run("display_pion_photon_truth.py", source, "--entries", *entries,
        "--prompt-csv", table, "--truth-time-offset-ns", args.truth_time_offset_ns,
        "--composite", "--top-tracks", 5, "--output-dir", out / "photons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trigger = sub.add_parser("trigger-skim", help="Rebuild the same 50 events with a trigger-relative gate")
    trigger.add_argument("directory", type=Path)
    trigger.add_argument("--trigger-index", type=int, default=0)
    trigger.add_argument("--truth-time-offset-ns", type=float, default=0.)
    trigger.set_defaults(func=trigger_skim)
    flipbook = sub.add_parser("seed-flipbook", help="Compare saved blind and all-prompt cone overlays")
    flipbook.add_argument("directory", type=Path)
    flipbook.add_argument("--entries", nargs="+", type=int, help="Original entries; defaults to all 50")
    flipbook.add_argument("--photon-truth", action="store_true", help="Include prompt emitter-attributed truth")
    flipbook.add_argument("--fit-frame", choices=("wcte", "wcsim"), default="wcte")
    flipbook.set_defaults(func=seed_flipbook)
    comparison = sub.add_parser("compare-hit-seeds", help="Compare saved straight fits against truth")
    comparison.add_argument("directory", type=Path)
    comparison.add_argument("--fits", default="hit_seed_comparison_v2.dict", help="Trusted saved fit dictionary")
    comparison.add_argument("--entries", nargs="+", type=int, default=[480, 868])
    comparison.add_argument("--fit-frame", choices=("wcte", "wcsim"), default="wcte")
    comparison.set_defaults(func=compare_hit_seeds)
    comparison.set_defaults(summary=False)
    all_prompt = sub.add_parser("all-prompt-pilot", help="Fit and summarize all 50 paired seed comparisons")
    all_prompt.add_argument("directory", type=Path)
    all_prompt.add_argument("--summarize-only", action="store_true")
    all_prompt.add_argument("--fit-frame", choices=("wcte", "wcsim"), default="wcte")
    all_prompt.set_defaults(func=all_prompt_pilot)
    for name, func in (("prepare", prepare), ("fit", fit), ("review", review)):
        p = sub.add_parser(name)
        p.add_argument("directory", type=Path)
        p.set_defaults(func=func)
        if name in ("fit", "review"):
            p.add_argument("--broad-seeds", action="store_true", help="Use the broader-seed fit variant")
        if name == "fit":
            p.add_argument("--all-prompt-only", action="store_true", help="Skip the first-ten direction fit")
            p.add_argument("--hit-seeds", type=int, nargs="+", metavar="ORIGINAL_ENTRY",
                           help="Run both hit-based challengers for these original NPZ entries")
            p.add_argument("--output-name", help="Optional new .dict filename inside the pilot directory")
        if name == "prepare":
            p.add_argument("--npz", required=True, type=Path)
            p.add_argument("--geofile", required=True, type=Path)
            p.add_argument("--vertex-cm", nargs=3, type=float, default=(0, 0, -125))
            p.add_argument("--max-events", type=int, default=1000)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--ke-min", type=float, help="Inclusive minimum true pion kinetic energy (MeV)")
            p.add_argument("--ke-max", type=float, help="Inclusive maximum true pion kinetic energy (MeV)")
        if name == "review":
            p.add_argument("--fit-frame", choices=("wcte", "wcsim"), default="wcte")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
