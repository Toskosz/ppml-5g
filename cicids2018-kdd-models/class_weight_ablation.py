#!/usr/bin/env python3
"""Class-weight and decision-threshold ablation for the CSE-CIC-IDS-2018 forests.

Run from this directory on the dataset machine. This workspace does not
execute the script (no dataset, no Concrete ML runtime).

    python class_weight_ablation.py                       # all needed experiments in one command
    python class_weight_ablation.py --grid passing        # only the 4 paper passing circuits
    python class_weight_ablation.py --fhe-top 0           # clear-mode ablation only (skip FHE)
    python class_weight_ablation.py --sim-rows 0          # full 400k-row TFHE simulation
    python class_weight_ablation.py --resume class_weight_runs/<timestamp>
    python class_weight_ablation.py --resume class_weight_runs/<timestamp> --report-only

Why: on CSE-CIC-IDS-2018, all 4 passing depth-3 circuits under
class_weight="balanced" exhibit elevated benign FPR (10.57%-11.35%).
Running with no extra flags executes the full ablation in one command:
  1) Fits all 9 weightings (balanced, none, precision-oriented <1, and
     intermediate 1.25..3) across all 8 feature sets and all CPU-viable
     shapes (depth 2 with trees 2..5, depth 3 with trees 2..3) at 5 bits.
  2) Evaluates both argmax (p >= 0.5) and a validation-selected threshold
     targeting benign FPR <= 5% while keeping attack F1 >= 0.70.
  3) Compiles, TFHE-simulates (50,000 stratified test rows by default), and
     times 100 real encrypted CPU records for the top eligible circuit per
     distinct weighting (skipping exact clear-prediction duplicates).

Everything else matches screen_feature_sets.py: Infilteration excluded,
same 2,000,000-row stratified sample at seed 0, same 60/20/20 split, same
min-max scaling fit on train, same RandomForestClassifier settings
(max_features=1.0, seed 0), same Concrete ML quantized fit.

Each invocation creates class_weight_runs/<local timestamp>/ holding run.log,
arguments.json, ablation.csv (appended per fit so a stopped run resumes
cleanly), report.txt, ablation_table.tex, and fhe_candidates.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

import screen_feature_sets as screen

SEED = screen.SEED
OUTPUT_ROOT = Path("class_weight_runs")
FEASIBLE_MAX_LEAVES = 32
DEFAULT_WEIGHTS = (
    "balanced",
    "none",
    "attack:0.5",
    "attack:0.25",
    "attack:1.25",
    "attack:1.5",
    "attack:1.75",
    "attack:2",
    "attack:3",
)

# Circuits that passed the 0.70s gate in fhe_runs/20261129_223029_092601.
PASSING_SETS = (
    "core+port",
    "core+segment+port",
)
PASSING_SHAPES = ((2, 3), (3, 3))

OP_ARGMAX = "argmax"
OP_THRESHOLD = "threshold"

FIELDS = [
    "weighting",
    "feature_set",
    "n_features",
    "n_estimators",
    "max_depth",
    "leaves",
    "n_bits",
    "operating_point",
    "threshold",
    "split",
    "attack_f1",
    "attack_precision",
    "attack_recall",
    "benign_fpr",
    "fit_seconds",
    "error",
] + [f"recall_{name}" for name in screen.ATTACK_FAMILIES]

FHE_FIELDS = [
    "weighting",
    "feature_set",
    "n_estimators",
    "max_depth",
    "n_bits",
    "threshold",
    "validation_f1",
    "validation_fpr",
    "clear_test_f1",
    "clear_test_fpr",
    "simulation_rows",
    "sim_argmax_f1",
    "sim_argmax_fpr",
    "sim_threshold_f1",
    "sim_threshold_fpr",
    "compile_seconds",
    "compiled_device",
    "real_records",
    "mean_inference_s",
    "std_inference_s",
    "gate_argmax",
    "gate_threshold",
    "error",
]


# --------------------------------------------------------------------------
# Weightings
# --------------------------------------------------------------------------


def parse_weighting(spec: str):
    """Return the scikit-learn class_weight value for a --weights entry."""
    text = spec.strip().lower()
    if text == "balanced":
        return "balanced"
    if text in ("none", "null"):
        return None
    if text.startswith("attack:"):
        try:
            weight = float(text.split(":", 1)[1])
        except ValueError as exc:
            raise SystemExit(f"bad weighting {spec!r}: {exc}") from exc
        if weight <= 0.0:
            raise SystemExit(f"bad weighting {spec!r}: weight must be > 0")
        return {0: 1.0, 1: weight}
    raise SystemExit(
        f"unknown weighting {spec!r}: use balanced, none, or attack:<positive float>"
    )


def make_forest(n_estimators: int, max_depth: int, n_bits: int, class_weight):
    """Same settings as screen_feature_sets.forest(), but class_weight is free."""
    from concrete.ml.sklearn.rf import RandomForestClassifier as ConcreteForest

    return ConcreteForest(
        n_bits=n_bits,
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=1.0,
        class_weight=class_weight,
        random_state=SEED,
        n_jobs=-1,
    )


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------


def fast_cpu_shapes() -> list[tuple[int, int]]:
    """Shapes within CSE-CIC-IDS-2018's <= 0.70s CPU latency envelope."""
    return [(trees, 2) for trees in screen.TREES] + [(2, 3), (3, 3)]


def feasible_shapes() -> list[tuple[int, int]]:
    return [
        (trees, depth)
        for depth in screen.DEPTHS
        for trees in screen.TREES
        if trees * 2**depth <= FEASIBLE_MAX_LEAVES
    ]


def build_jobs(
    grid: str, bits: list[int], only: list[str] | None
) -> list[tuple[str, int, int, int]]:
    """(feature_set, trees, depth, n_bits) jobs in a stable order."""
    names = [name for name, _specs in screen.feature_sets()]
    jobs: list[tuple[str, int, int, int]] = []
    for name in names:
        if only and name not in only:
            continue
        if grid == "passing":
            if name not in PASSING_SETS:
                continue
            shapes = list(PASSING_SHAPES)
        elif grid == "fast":
            shapes = fast_cpu_shapes()
        elif grid == "full":
            shapes = [(t, d) for d in screen.DEPTHS for t in screen.TREES]
        else:
            shapes = feasible_shapes()
        for trees, depth in shapes:
            for n_bits in bits:
                jobs.append((name, trees, depth, n_bits))
    return jobs


# --------------------------------------------------------------------------
# Threshold sweep (validation-only selection)
# --------------------------------------------------------------------------


def threshold_curve(scores: np.ndarray, truth: np.ndarray):
    """Metrics of 'attack iff score >= t' for every distinct score t."""
    truth = truth.astype(np.float64)
    thresholds, inverse = np.unique(scores, return_inverse=True)
    positives = np.bincount(inverse, weights=truth, minlength=len(thresholds))
    negatives = np.bincount(inverse, weights=1.0 - truth, minlength=len(thresholds))
    total_pos = float(positives.sum())
    total_neg = float(negatives.sum())
    tp = np.cumsum(positives[::-1])[::-1]
    fp = np.cumsum(negatives[::-1])[::-1]
    denom = tp + fp + total_pos
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    fpr = fp / total_neg if total_neg > 0 else np.zeros_like(fp)
    return thresholds, f1, fpr


def choose_threshold(
    scores: np.ndarray, truth: np.ndarray, target_fpr: float
) -> float | None:
    """Highest validation F1 with validation FPR <= target; None if infeasible."""
    thresholds, f1, fpr = threshold_curve(scores, truth)
    eligible = np.flatnonzero(fpr <= target_fpr)
    if len(eligible) == 0:
        return None
    best = max(eligible, key=lambda i: (float(f1[i]), -float(fpr[i]), float(thresholds[i])))
    return float(thresholds[best])


# --------------------------------------------------------------------------
# One fit
# --------------------------------------------------------------------------


def error_rows(shared: dict, message: str) -> list[dict]:
    rows = []
    for split_name in ("validation", "test"):
        row = {field: "" for field in FIELDS}
        row.update(shared)
        row.update(
            {"operating_point": OP_ARGMAX, "split": split_name, "error": message}
        )
        rows.append(row)
    return rows


def run_fit(
    weighting: str,
    feature_set: str,
    trees: int,
    depth: int,
    n_bits: int,
    matrices: dict[str, np.ndarray],
    y_binary: np.ndarray,
    family: np.ndarray,
    splits: dict[str, np.ndarray],
    target_fpr: float,
    log: Callable[[str], None],
) -> list[dict]:
    shared = {
        "weighting": weighting,
        "feature_set": feature_set,
        "n_features": matrices["train"].shape[1],
        "n_estimators": trees,
        "max_depth": depth,
        "leaves": trees * 2**depth,
        "n_bits": n_bits,
        "fit_seconds": "",
        "error": "",
    }
    try:
        model = make_forest(trees, depth, n_bits, parse_weighting(weighting))
        started = time.perf_counter()
        model.fit(matrices["train"], y_binary[splits["train"]])
        shared["fit_seconds"] = f"{time.perf_counter() - started:.3f}"

        truth = {name: y_binary[splits[name]] for name in ("validation", "test")}
        fams = {name: family[splits[name]] for name in ("validation", "test")}
        argmax_pred = {
            name: screen.predict_labels(model, matrices[name], True)
            for name in ("validation", "test")
        }
        attack_score = {
            name: np.asarray(
                model.predict_proba(matrices[name], fhe="disable")
            )[:, 1].astype(np.float64)
            for name in ("validation", "test")
        }
        del model
    except Exception as exc:
        log(f"{weighting} {feature_set}/trees{trees}_depth{depth}/q{n_bits}: "
            f"FAILED {type(exc).__name__}: {exc}")
        log(traceback.format_exc().rstrip())
        return error_rows(shared, f"{type(exc).__name__}: {exc}")

    rows: list[dict] = []

    def emit(op: str, threshold: float, preds: dict[str, np.ndarray]) -> None:
        for split_name in ("validation", "test"):
            metrics = screen.score_split(truth[split_name], fams[split_name], preds[split_name])
            row = {field: "" for field in FIELDS}
            row.update(shared)
            row.update(metrics)
            row.update(
                {
                    "operating_point": op,
                    "threshold": f"{threshold:.6f}",
                    "split": split_name,
                }
            )
            rows.append(row)

    emit(OP_ARGMAX, 0.5, argmax_pred)

    chosen = choose_threshold(attack_score["validation"], truth["validation"], target_fpr)
    if chosen is None:
        log(
            f"{weighting} {feature_set}/trees{trees}_depth{depth}/q{n_bits}: "
            f"no validation threshold reaches benign FPR <= {target_fpr:.3f}"
        )
    else:
        emit(
            OP_THRESHOLD,
            chosen,
            {name: (attack_score[name] >= chosen).astype(int) for name in attack_score},
        )
    return rows


# --------------------------------------------------------------------------
# CSV / resume
# --------------------------------------------------------------------------


def append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def done_keys(rows: list[dict]) -> set[tuple]:
    return {
        (r["weighting"], r["feature_set"], int(r["n_estimators"]), int(r["max_depth"]), int(r["n_bits"]))
        for r in rows
        if not r.get("error")
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------


def num(row: dict, key: str) -> float:
    return float(row[key])


def pair_up(rows: list[dict]) -> list[dict]:
    """Join validation and test rows into one record per fit and operating point."""
    by_key: dict[tuple, dict] = {}
    for row in rows:
        if row.get("error"):
            continue
        key = (
            row["weighting"],
            row["feature_set"],
            int(row["n_estimators"]),
            int(row["max_depth"]),
            int(row["n_bits"]),
            row["operating_point"],
        )
        entry = by_key.setdefault(
            key,
            {
                "weighting": key[0],
                "feature_set": key[1],
                "trees": key[2],
                "depth": key[3],
                "bits": key[4],
                "op": key[5],
                "threshold": float(row["threshold"]),
            },
        )
        prefix = "val" if row["split"] == "validation" else "test"
        entry[f"{prefix}_f1"] = num(row, "attack_f1")
        entry[f"{prefix}_fpr"] = num(row, "benign_fpr")
        entry[f"{prefix}_precision"] = num(row, "attack_precision")
        entry[f"{prefix}_recall"] = num(row, "attack_recall")
    return [e for e in by_key.values() if "val_f1" in e and "test_f1" in e]


def shape_text(entry: dict) -> str:
    return f"{entry['feature_set']} ({entry['trees']},{entry['depth']},{entry['bits']})"


def line(entry: dict) -> str:
    return (
        f"{shape_text(entry)}  thr={entry['threshold']:.3f}  "
        f"val F1={entry['val_f1']:.4f} FPR={entry['val_fpr']:.4f}  "
        f"test F1={entry['test_f1']:.4f} P={entry['test_precision']:.4f} "
        f"R={entry['test_recall']:.4f} FPR={entry['test_fpr']:.4f}"
    )


def eligible(entry: dict, target_f1: float, target_fpr: float) -> bool:
    return entry["val_f1"] >= target_f1 and entry["val_fpr"] <= target_fpr


def rank_key(entry: dict) -> tuple:
    return (entry["val_f1"], -entry["val_fpr"])


def weighting_order(entries: list[dict]) -> list[str]:
    seen: list[str] = []
    for entry in entries:
        if entry["weighting"] not in seen:
            seen.append(entry["weighting"])
    return seen


def build_report(
    run_dir: Path,
    args: argparse.Namespace,
    rows: list[dict],
    fhe_rows: list[dict],
) -> None:
    entries = pair_up(rows)
    target_f1, target_fpr = args.target_f1, args.target_fpr
    out = [
        "CSE-CIC-IDS-2018 class-weight and decision-threshold ablation",
        f"seed={SEED} sample_rows={args.sample_rows} grid={args.grid} bits={list(args.bits)}",
        f"eligible = validation attack F1 >= {target_f1:.2f} and validation benign FPR <= {target_fpr:.3f}",
        "Infilteration is excluded per STATUS.md scope.",
        "Models are quantized Concrete ML forests scored with fhe='disable'. Same split, features,",
        "scaling, seed, and forest settings as screen_feature_sets.py. Only class_weight differs.",
        "argmax: attack iff p(attack) >= 0.5. threshold: attack iff p(attack) >= t, with t chosen",
        "on validation only (max validation F1 subject to the validation FPR target).",
        "Flows from the same capture day/session can sit on both sides of the row split, so these",
        "scores are optimistic. The comparison between weightings is what matters.",
        "",
    ]

    out.append("== Best eligible model per weighting and operating point (selected on validation) ==")
    for weighting in weighting_order(entries):
        for op in (OP_ARGMAX, OP_THRESHOLD):
            pool = [e for e in entries if e["weighting"] == weighting and e["op"] == op]
            if not pool:
                continue
            ok = [e for e in pool if eligible(e, target_f1, target_fpr)]
            out.append(f"[{weighting} | {op}] {len(ok)}/{len(pool)} models eligible")
            if ok:
                out.append("    best eligible : " + line(max(ok, key=rank_key)))
            above = [e for e in pool if e["val_f1"] >= target_f1]
            if above:
                out.append(
                    "    lowest FPR with F1>=gate : "
                    + line(min(above, key=lambda e: (e["val_fpr"], -e["val_f1"])))
                )
            else:
                out.append(f"    no model reaches validation F1 >= {target_f1:.2f}")
            out.append("    highest F1    : " + line(max(pool, key=rank_key)))
    out.append("")

    out.append("== The paper's 4 passing circuits (core+port, core+segment+port x trees {2,3}, depth 3, 5 bits) ==")
    out.append("test F1 / test benign FPR at each weighting (argmax | threshold)")
    paper_keys = [
        (name, trees, 3, 5) for name in PASSING_SETS for trees, _ in PASSING_SHAPES
    ]
    index = {
        (e["weighting"], e["feature_set"], e["trees"], e["depth"], e["bits"], e["op"]): e
        for e in entries
    }
    for fset, trees, depth, bits in paper_keys:
        if not any((w, fset, trees, depth, bits, OP_ARGMAX) in index for w in weighting_order(entries)):
            continue
        out.append(f"{fset} trees={trees} depth={depth} q{bits}")
        for weighting in weighting_order(entries):
            a = index.get((weighting, fset, trees, depth, bits, OP_ARGMAX))
            t = index.get((weighting, fset, trees, depth, bits, OP_THRESHOLD))
            if a is None and t is None:
                continue
            left = f"F1={a['test_f1']:.4f} FPR={a['test_fpr']:.4f}" if a else "n/a"
            right = (
                f"thr={t['threshold']:.3f} F1={t['test_f1']:.4f} FPR={t['test_fpr']:.4f}"
                if t
                else "no feasible threshold"
            )
            out.append(f"    {weighting:14} {left}  |  {right}")
    out.append("")

    if fhe_rows:
        out.append("== FHE simulation of the top eligible circuits per weighting ==")
        for row in fhe_rows:
            if row.get("error"):
                out.append(f"{row['weighting']} {row['feature_set']} ERROR {row['error']}")
                continue
            out.append(
                f"{row['weighting']:14} {row['feature_set']} "
                f"({row['n_estimators']},{row['max_depth']},{row['n_bits']}) "
                f"sim argmax F1={float(row['sim_argmax_f1']):.4f} FPR={float(row['sim_argmax_fpr']):.4f} | "
                f"sim thr={row.get('threshold') or 'n/a'} "
                f"F1={row.get('sim_threshold_f1') or 'n/a'} "
                f"FPR={row.get('sim_threshold_fpr') or 'n/a'} | "
                f"mean inference={row.get('mean_inference_s') or 'not timed'} "
                f"gate(argmax)={row.get('gate_argmax') or 'n/a'} "
                f"gate(thr)={row.get('gate_threshold') or 'n/a'}"
            )
        out.append("")

    (run_dir / "report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    write_table(run_dir / "ablation_table.tex", entries, args)


def write_table(path: Path, entries: list[dict], args: argparse.Namespace) -> None:
    """One row per weighting and operating point: best eligible, else highest F1."""
    lines = [
        "% Auto-generated by class_weight_ablation.py. Test metrics; model chosen on validation.",
        "\\begin{tabular}{llllrrr}",
        "\\toprule",
        "\\textbf{Weighting} & \\textbf{Operating pt.} & \\textbf{Feature set} & "
        "\\textbf{$(t,d,b)$} & \\textbf{Test F1} & \\textbf{Test FPR} & \\textbf{Eligible} \\\\",
        "\\midrule",
    ]
    for weighting in weighting_order(entries):
        for op in (OP_ARGMAX, OP_THRESHOLD):
            pool = [e for e in entries if e["weighting"] == weighting and e["op"] == op]
            if not pool:
                continue
            ok = [e for e in pool if eligible(e, args.target_f1, args.target_fpr)]
            best = max(ok or pool, key=rank_key)
            op_text = op if op == OP_ARGMAX else f"thr.\\ {best['threshold']:.2f}"
            lines.append(
                f"\\texttt{{{weighting.replace('_', chr(92) + '_')}}} & {op_text} & "
                f"\\texttt{{{best['feature_set']}}} & "
                f"$({best['trees']},{best['depth']},{best['bits']})$ & "
                f"${best['test_f1']:.4f}$ & ${100 * best['test_fpr']:.2f}\\%$ & "
                f"{'yes' if ok else 'no'} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Optional FHE stage
# --------------------------------------------------------------------------


def select_fhe_candidates(
    entries: list[dict],
    args: argparse.Namespace,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """Top K eligible circuits per weighting, deduplicating identical clear models."""
    picks: list[dict] = []
    argmax_map = {
        (e["weighting"], e["feature_set"], e["trees"], e["depth"], e["bits"]): e
        for e in entries
        if e["op"] == OP_ARGMAX
    }
    thresholds = {
        (e["weighting"], e["feature_set"], e["trees"], e["depth"], e["bits"]): e["threshold"]
        for e in entries
        if e["op"] == OP_THRESHOLD
    }
    seen_signatures: dict[tuple, str] = {}
    for weighting in weighting_order(entries):
        pool = [
            e
            for e in entries
            if e["weighting"] == weighting and eligible(e, args.target_f1, args.target_fpr)
        ]
        seen: set[tuple] = set()
        for entry in sorted(pool, key=rank_key, reverse=True):
            key = (weighting, entry["feature_set"], entry["trees"], entry["depth"], entry["bits"])
            if key in seen:
                continue
            seen.add(key)
            arg_entry = argmax_map.get(key, entry)
            signature = (
                entry["feature_set"],
                entry["trees"],
                entry["depth"],
                entry["bits"],
                round(arg_entry["val_f1"], 6),
                round(arg_entry["val_fpr"], 6),
                round(arg_entry["test_f1"], 6),
                round(arg_entry["test_fpr"], 6),
            )
            if not args.no_fhe_dedup and signature in seen_signatures:
                if log is not None:
                    log(
                        f"FHE dedup: skipping {weighting} {entry['feature_set']}"
                        f"/trees{entry['trees']}_depth{entry['depth']}/q{entry['bits']} "
                        f"(identical clear argmax metrics to {seen_signatures[signature]})."
                    )
                if len(seen) >= args.fhe_top:
                    break
                continue
            seen_signatures[signature] = weighting
            picks.append(
                {
                    "weighting": weighting,
                    "feature_set": entry["feature_set"],
                    "trees": entry["trees"],
                    "depth": entry["depth"],
                    "bits": entry["bits"],
                    "threshold": thresholds.get(key),
                    "val_f1": entry["val_f1"],
                    "val_fpr": entry["val_fpr"],
                    "clear_test_f1": entry["test_f1"],
                    "clear_test_fpr": entry["test_fpr"],
                }
            )
            if len(seen) >= args.fhe_top:
                break
    return picks


def simulate_scores(model, values: np.ndarray, batch: int, log, label: str) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    step = max(batch, len(values) // 10)
    next_log = step
    for start in range(0, len(values), batch):
        end = min(start + batch, len(values))
        out[start:end] = np.asarray(
            model.predict_proba(values[start:end], fhe="simulate")
        )[:, 1]
        if end >= next_log:
            log(f"{label}: simulated {end:,}/{len(values):,}")
            next_log += step
    return out


def run_fhe_stage(
    args: argparse.Namespace,
    run_dir: Path,
    log: Callable[[str], None],
    columns,
    y_binary: np.ndarray,
    family: np.ndarray,
    splits: dict[str, np.ndarray],
    rows: list[dict],
) -> list[dict]:
    import compile_screen_fhe as cfhe

    compile_for_device, save_fhe_model = cfhe.import_compile_helpers()
    specs_by_name = {name: specs for name, specs in screen.feature_sets()}
    candidates = select_fhe_candidates(pair_up(rows), args, log=log)
    log(f"FHE stage: {len(candidates)} candidate circuits (top {args.fhe_top} per eligible weighting).")
    if not candidates:
        return []

    test_family = family[splits["test"]]
    test_truth = y_binary[splits["test"]]
    if args.sim_rows > 0:
        sim_index = np.array(sorted(cfhe.choose_indices(test_family, args.sim_rows, SEED, log)))
    else:
        sim_index = np.arange(len(test_family))
    latency_index = (
        list(cfhe.choose_indices(test_family, args.fhe_records, SEED, log))
        if args.fhe_records > 0
        else []
    )

    csv_path = run_dir / "fhe_candidates.csv"
    results: list[dict] = []
    for number, cand in enumerate(candidates, start=1):
        label = (
            f"{cand['weighting']} {cand['feature_set']}/trees{cand['trees']}"
            f"_depth{cand['depth']}/q{cand['bits']}"
        )
        log(f"[{number}/{len(candidates)}] {label}: refitting for compilation...")
        result = {
            "weighting": cand["weighting"],
            "feature_set": cand["feature_set"],
            "n_estimators": cand["trees"],
            "max_depth": cand["depth"],
            "n_bits": cand["bits"],
            "threshold": "" if cand["threshold"] is None else f"{cand['threshold']:.6f}",
            "validation_f1": f"{cand['val_f1']:.6f}",
            "validation_fpr": f"{cand['val_fpr']:.6f}",
            "clear_test_f1": f"{cand['clear_test_f1']:.6f}",
            "clear_test_fpr": f"{cand['clear_test_fpr']:.6f}",
            "error": "",
        }
        try:
            matrices = screen.scaled_matrices(columns, specs_by_name[cand["feature_set"]], splits)
            model = make_forest(
                cand["trees"], cand["depth"], cand["bits"], parse_weighting(cand["weighting"])
            )
            model.fit(matrices["train"], y_binary[splits["train"]])

            compile_rows = matrices["train"]
            if args.compile_rows > 0 and args.compile_rows < len(compile_rows):
                compile_rows = compile_rows[: args.compile_rows]
            started = time.perf_counter()
            _circuit, device = compile_for_device(
                model, compile_rows, device=args.device, log_fn=log, p_error=args.p_error
            )
            result["compile_seconds"] = f"{time.perf_counter() - started:.1f}"
            result["compiled_device"] = device
            log(f"{label}: compiled in {result['compile_seconds']}s on device={device}.")

            sim_values = matrices["test"][sim_index]
            scores = simulate_scores(model, sim_values, cfhe.SIM_BATCH_ROWS, log, label)
            sim_truth = test_truth[sim_index]
            sim_family = test_family[sim_index]
            result["simulation_rows"] = int(len(sim_index))

            argmax_metrics = screen.score_split(sim_truth, sim_family, (scores >= 0.5).astype(int))
            result["sim_argmax_f1"] = f"{argmax_metrics['attack_f1']:.6f}"
            result["sim_argmax_fpr"] = f"{argmax_metrics['benign_fpr']:.6f}"
            thr_metrics = None
            if cand["threshold"] is not None:
                thr_metrics = screen.score_split(
                    sim_truth, sim_family, (scores >= cand["threshold"]).astype(int)
                )
                result["sim_threshold_f1"] = f"{thr_metrics['attack_f1']:.6f}"
                result["sim_threshold_fpr"] = f"{thr_metrics['benign_fpr']:.6f}"
            log(
                f"{label}: sim argmax F1={argmax_metrics['attack_f1']:.4f} "
                f"FPR={argmax_metrics['benign_fpr']:.4f}"
                + (
                    f", thr={cand['threshold']:.3f} F1={thr_metrics['attack_f1']:.4f} "
                    f"FPR={thr_metrics['benign_fpr']:.4f}"
                    if thr_metrics
                    else ""
                )
            )

            inference_ok = True
            if latency_index:
                slug = (
                    f"{cand['weighting'].replace(':', '')}_{cand['feature_set']}"
                    f"_trees{cand['trees']}_depth{cand['depth']}_q{cand['bits']}"
                )
                model_dir = run_dir / "fhe" / slug / device
                save_fhe_model(
                    str(model_dir),
                    model,
                    device,
                    meta={
                        "weighting": cand["weighting"],
                        "feature_set": cand["feature_set"],
                        "n_estimators": cand["trees"],
                        "max_depth": cand["depth"],
                        "n_bits": cand["bits"],
                        "p_error": float(args.p_error),
                        "compiled_device": device,
                    },
                )
                del model
                screen.release_memory()
                latency = cfhe.measure_roundtrip(
                    model_dir, np.ascontiguousarray(matrices["test"][latency_index]), log
                )
                result["real_records"] = int(latency["n_records"])
                result["mean_inference_s"] = f"{latency['mean_inference_s']:.6f}"
                result["std_inference_s"] = f"{latency['std_inference_s']:.6f}"
                inference_ok = latency["mean_inference_s"] <= cfhe.MAX_INFERENCE_S
                log(f"{label}: mean inference={result['mean_inference_s']}s on {result['real_records']} records.")
            else:
                del model

            def gate(f1: float, fpr: float) -> str:
                ok = f1 >= args.target_f1 and fpr <= args.target_fpr and inference_ok
                return "PASS" if ok else "FAIL"

            result["gate_argmax"] = gate(argmax_metrics["attack_f1"], argmax_metrics["benign_fpr"])
            if thr_metrics is not None:
                result["gate_threshold"] = gate(thr_metrics["attack_f1"], thr_metrics["benign_fpr"])
            del matrices
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            log(f"{label}: FAILED {result['error']}")
            log(traceback.format_exc().rstrip())
        screen.release_memory()
        results.append(result)
        append_csv(csv_path, FHE_FIELDS, [result])
    return results


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--grid",
        choices=("fast", "passing", "feasible", "full"),
        default="fast",
    )
    parser.add_argument("--weights", nargs="+", default=list(DEFAULT_WEIGHTS))
    parser.add_argument("--bits", nargs="+", type=int, default=[5])
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=[name for name, _s in screen.feature_sets()],
    )
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--target-f1", type=float, default=0.70)
    parser.add_argument("--sample-rows", type=int, default=screen.DEFAULT_SAMPLE_ROWS)
    parser.add_argument("--data-dir", type=Path, default=screen.DATA_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="reuse a run directory")
    parser.add_argument("--report-only", action="store_true", help="with --resume: rebuild report from ablation.csv")
    parser.add_argument("--fhe-top", type=int, default=1, help="compile and simulate top K eligible per weighting (0 = off)")
    parser.add_argument("--fhe-records", type=int, default=100, help="real encrypted records to time per circuit")
    parser.add_argument("--sim-rows", type=int, default=50000, help="test rows to simulate (0 = all)")
    parser.add_argument("--compile-rows", type=int, default=0, help="calibration rows for compile (0 = all train)")
    parser.add_argument("--no-fhe-dedup", action="store_true", help="compile every eligible weighting even if clear argmax metrics match")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--p-error", type=float, default=0.01)
    args = parser.parse_args()
    if args.sample_rows <= 0:
        raise SystemExit(
            f"Refusing --sample-rows <= 0: pass a positive count (default {screen.DEFAULT_SAMPLE_ROWS})."
        )
    if args.report_only and not args.resume:
        raise SystemExit("--report-only needs --resume <run dir>")
    if not 0.0 < args.target_fpr < 1.0:
        raise SystemExit("--target-fpr must be in (0, 1)")
    for spec in args.weights:
        parse_weighting(spec)
    if len(set(args.weights)) != len(args.weights):
        raise SystemExit("duplicate --weights entries")
    return args


def main() -> None:
    args = parse_args()
    if args.resume:
        run_dir = args.resume
        if not run_dir.is_dir():
            raise SystemExit(f"{run_dir} is not a directory")
    else:
        run_dir = args.out if args.out is not None else None
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=False)
        else:
            OUTPUT_ROOT.mkdir(exist_ok=True)
            run_dir = screen.create_run_dir(OUTPUT_ROOT)
    log = screen.make_logger(run_dir)
    csv_path = run_dir / "ablation.csv"

    if args.report_only:
        rows = read_rows(csv_path)
        fhe_rows = read_rows(run_dir / "fhe_candidates.csv")
        build_report(run_dir, args, rows, fhe_rows)
        log(f"Report rebuilt: {run_dir / 'report.txt'}")
        return

    if not args.resume:
        write_json(
            run_dir / "arguments.json",
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
    if not screen.discover_csvs(args.data_dir):
        raise SystemExit(f"run this from cicids2018-kdd-models so {args.data_dir}/*.csv resolves")

    frame, family = screen.load_frame(
        sample_rows=args.sample_rows, data_dir=args.data_dir, log=log
    )
    y_binary = (family != 0).astype(int)
    splits = screen.split_indices(family)
    columns = screen.transformed_columns(frame)
    del frame
    screen.release_memory()
    benign_share = float(np.mean(y_binary[splits["train"]] == 0))
    log(
        f"train/validation/test={len(splits['train'])}/{len(splits['validation'])}/{len(splits['test'])}; "
        f"benign share of train={benign_share:.4f}; balanced attack:benign weight ratio="
        f"{benign_share / (1.0 - benign_share):.3f}."
    )
    screen.write_split_counts(run_dir / "split_counts.csv", family, splits)

    specs_by_name = {name: specs for name, specs in screen.feature_sets()}
    jobs = build_jobs(args.grid, list(args.bits), args.only)
    rows = read_rows(csv_path)
    finished = done_keys(rows)
    total = len(jobs) * len(args.weights)
    log(
        f"grid={args.grid}: {len(jobs)} shapes x {len(args.weights)} weightings = {total} fits "
        f"({len(finished)} already done)."
    )

    count = 0
    for feature_set in dict.fromkeys(job[0] for job in jobs):
        matrices = None
        for job in (j for j in jobs if j[0] == feature_set):
            _name, trees, depth, n_bits = job
            for weighting in args.weights:
                count += 1
                key = (weighting, feature_set, trees, depth, n_bits)
                label = f"{weighting} {feature_set}/trees{trees}_depth{depth}/q{n_bits}"
                if key in finished:
                    log(f"[{count}/{total}] {label}: already in ablation.csv, skipping.")
                    continue
                if matrices is None:
                    matrices = screen.scaled_matrices(columns, specs_by_name[feature_set], splits)
                log(f"[{count}/{total}] {label}: fitting...")
                produced = run_fit(
                    weighting, feature_set, trees, depth, n_bits, matrices,
                    y_binary, family, splits, args.target_fpr, log,
                )
                append_csv(csv_path, FIELDS, produced)
                rows.extend(produced)
                for row in produced:
                    if row.get("error") or row["split"] != "test":
                        continue
                    log(
                        f"  {row['operating_point']:9} thr={row['threshold']} test "
                        f"F1={float(row['attack_f1']):.4f} FPR={float(row['benign_fpr']):.4f}"
                    )
                screen.release_memory()
        del matrices
        screen.release_memory()

    rows = read_rows(csv_path)
    fhe_rows: list[dict] = []
    if args.fhe_top > 0:
        fhe_rows = run_fhe_stage(args, run_dir, log, columns, y_binary, family, splits, rows)
    build_report(run_dir, args, rows, fhe_rows)
    log(f"Ablation complete. Read {run_dir / 'report.txt'}")


if __name__ == "__main__":
    sys.exit(main())
