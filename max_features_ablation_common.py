"""Shared runner for per-dataset max_features ablations (bagged vs. subsampled trees).

Imported by <dataset-dir>/max_features_ablation.py; not run directly.
"""

from __future__ import annotations

import argparse
import csv
import gc
import statistics
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

OUTPUT_ROOT = Path("max_features_runs")
FEASIBLE_MAX_LEAVES = 32
BASELINE = "1.0"

FIELDS = [
    "max_features",
    "seed",
    "feature_set",
    "n_features",
    "n_estimators",
    "max_depth",
    "n_bits",
    "split",
    "attack_f1",
    "attack_precision",
    "attack_recall",
    "benign_fpr",
    "fit_seconds",
    "error",
]


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-specific wiring around a directory's screen_feature_sets module."""

    dataset_name: str
    dir_name: str
    screen: Any
    passing_circuits: tuple[tuple[str, int, int, int], ...]
    add_data_args: Callable[[argparse.ArgumentParser], None]
    validate_data_args: Callable[[argparse.Namespace], None]
    load_data: Callable[[argparse.Namespace, Callable[[str], None]], tuple[dict, np.ndarray, np.ndarray, dict]]
    description: str


def make_sampled_csv_handlers(screen: Any, dir_name: str, pattern: str):
    """Build arg/validation/loader callables for sampled CSV datasets (2017 & 2018)."""

    def add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--sample-rows", type=int, default=screen.DEFAULT_SAMPLE_ROWS)
        parser.add_argument("--data-dir", type=Path, default=screen.DATA_DIR)

    def validate(args: argparse.Namespace) -> None:
        if args.sample_rows <= 0:
            raise SystemExit(
                f"Refusing --sample-rows <= 0 (default {screen.DEFAULT_SAMPLE_ROWS})."
            )

    def load(args: argparse.Namespace, log: Callable[[str], None]):
        if not screen.discover_csvs(args.data_dir):
            raise SystemExit(f"run this from {dir_name} so {args.data_dir}/{pattern} resolves")
        frame, family = screen.load_frame(
            sample_rows=args.sample_rows, data_dir=args.data_dir, log=log
        )
        y_binary = (family != 0).astype(int)
        splits = screen.split_indices(family)
        columns = screen.transformed_columns(frame)
        del frame
        return columns, y_binary, family, splits

    return add_args, validate, load


def _release_memory(screen: Any) -> None:
    fn = getattr(screen, "release_memory", None)
    if fn is not None:
        fn()
    else:
        gc.collect()


def parse_max_features(spec: str):
    """scikit-learn max_features value: sqrt, log2, or a float in (0, 1]."""
    text = spec.strip().lower()
    if text in ("sqrt", "log2"):
        return text
    try:
        value = float(text)
    except ValueError as exc:
        raise SystemExit(f"bad max_features {spec!r}: {exc}") from exc
    if not 0.0 < value <= 1.0:
        raise SystemExit(f"bad max_features {spec!r}: use sqrt, log2, or a float in (0, 1]")
    return value


def make_forest(trees: int, depth: int, n_bits: int, max_features, seed: int):
    """Same settings as screen_feature_sets.forest(), but max_features and seed are free."""
    from concrete.ml.sklearn.rf import RandomForestClassifier as ConcreteForest

    return ConcreteForest(
        n_bits=n_bits,
        n_estimators=trees,
        max_depth=depth,
        max_features=max_features,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def build_jobs(
    config: DatasetConfig,
    grid: str,
    bits: list[int] | None,
    only: list[str] | None,
) -> list[tuple[str, int, int, int]]:
    """Build ordered (feature_set, trees, depth, n_bits) jobs."""
    screen = config.screen
    names = [name for name, _specs in screen.feature_sets()]
    only_set = set(only) if only else None

    if grid == "passing":
        if bits is None:
            return [
                job
                for job in config.passing_circuits
                if only_set is None or job[0] in only_set
            ]
        seen_shapes: dict[str, list[tuple[int, int]]] = {}
        for fset, trees, depth, _b in config.passing_circuits:
            if only_set is not None and fset not in only_set:
                continue
            bucket = seen_shapes.setdefault(fset, [])
            if (trees, depth) not in bucket:
                bucket.append((trees, depth))
        return [
            (fset, trees, depth, n_bits)
            for fset in names
            if fset in seen_shapes
            for trees, depth in seen_shapes[fset]
            for n_bits in bits
        ]

    target_bits = bits if bits is not None else [5]
    shapes = [
        (t, d)
        for d in screen.DEPTHS
        for t in screen.TREES
        if t * 2**d <= FEASIBLE_MAX_LEAVES
    ]
    return [
        (name, trees, depth, n_bits)
        for name in names
        if only_set is None or name in only_set
        for trees, depth in shapes
        for n_bits in target_bits
    ]


def append_csv(path: Path, rows: list[dict]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def done_keys(rows: list[dict]) -> set[tuple]:
    return {
        (
            r["max_features"],
            int(r["seed"]),
            r["feature_set"],
            int(r["n_estimators"]),
            int(r["max_depth"]),
            int(r["n_bits"]),
        )
        for r in rows
        if not r.get("error")
    }


def run_fit(
    screen: Any,
    mf_text: str,
    seed: int,
    feature_set: str,
    trees: int,
    depth: int,
    n_bits: int,
    matrices: dict[str, np.ndarray],
    y_binary: np.ndarray,
    family: np.ndarray,
    splits: dict[str, np.ndarray],
    log: Callable[[str], None],
) -> list[dict]:
    shared = {
        "max_features": mf_text,
        "seed": seed,
        "feature_set": feature_set,
        "n_features": matrices["train"].shape[1],
        "n_estimators": trees,
        "max_depth": depth,
        "n_bits": n_bits,
        "fit_seconds": "",
        "error": "",
    }
    rows: list[dict] = []
    try:
        model = make_forest(trees, depth, n_bits, parse_max_features(mf_text), seed)
        started = time.perf_counter()
        model.fit(matrices["train"], y_binary[splits["train"]])
        shared["fit_seconds"] = f"{time.perf_counter() - started:.3f}"
        for split_name in ("validation", "test"):
            predicted = screen.predict_labels(model, matrices[split_name], True)
            metrics = screen.score_split(
                y_binary[splits[split_name]], family[splits[split_name]], predicted
            )
            rows.append({**shared, **metrics, "split": split_name})
        del model
    except Exception as exc:  # one failing fit must not stop the sweep
        log(f"{mf_text} s{seed} {feature_set}/t{trees}_d{depth}/q{n_bits}: "
            f"FAILED {type(exc).__name__}: {exc}")
        log(traceback.format_exc().rstrip())
        message = f"{type(exc).__name__}: {exc}"
        rows = [{**shared, "split": s, "error": message} for s in ("validation", "test")]
    return rows


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def build_report(
    config: DatasetConfig,
    run_dir: Path,
    args: argparse.Namespace,
    rows: list[dict],
) -> None:
    # group[(feature_set, trees, depth, bits)][max_features][split] -> list of (f1, fpr)
    group: dict[tuple, dict[str, dict[str, list[tuple[float, float]]]]] = {}
    for r in rows:
        if r.get("error"):
            continue
        key = (r["feature_set"], int(r["n_estimators"]), int(r["max_depth"]), int(r["n_bits"]))
        cell = group.setdefault(key, {}).setdefault(r["max_features"], {"validation": [], "test": []})
        cell[r["split"]].append((float(r["attack_f1"]), float(r["benign_fpr"])))

    bits_text = list(args.bits) if args.bits is not None else "passing-circuit bits"
    out = [
        f"{config.dataset_name} max_features ablation (clear mode, quantized Concrete ML forests)",
        f"grid={args.grid} bits={bits_text} seeds={list(args.seeds)} "
        f"max_features={list(args.max_features)}",
        "Same split, features, scaling and class_weight='balanced' as screen_feature_sets.py.",
        "Mean +- std over forest seeds.",
        "",
        "== Per shape: test attack F1 / benign FPR (mean +- std over seeds) ==",
    ]
    deltas: dict[str, list[float]] = {}
    for key in sorted(group):
        fset, trees, depth, bits = key
        out.append(f"{fset} (trees={trees}, depth={depth}, q{bits})")
        base = group[key].get(BASELINE)
        base_f1 = mean_std([v[0] for v in base["test"]])[0] if base and base["test"] else None
        for mf in args.max_features:
            cell = group[key].get(mf)
            if not cell or not cell["test"]:
                continue
            f1_m, f1_s = mean_std([v[0] for v in cell["test"]])
            fpr_m, fpr_s = mean_std([v[1] for v in cell["test"]])
            val_m = mean_std([v[0] for v in cell["validation"]])[0] if cell["validation"] else float("nan")
            extra = ""
            if base_f1 is not None and mf != BASELINE:
                deltas.setdefault(mf, []).append(f1_m - base_f1)
                extra = f"  dF1 vs {BASELINE}={f1_m - base_f1:+.4f}"
            out.append(
                f"    {mf:>6}: val F1={val_m:.4f}  test F1={f1_m:.4f}+-{f1_s:.4f}  "
                f"test FPR={fpr_m:.4f}+-{fpr_s:.4f}{extra}"
            )
    out += ["", f"== Summary: mean test-F1 change vs max_features={BASELINE} across shapes =="]
    for mf, values in deltas.items():
        better = sum(1 for v in values if v > 0)
        out.append(
            f"    {mf:>6}: mean dF1={statistics.fmean(values):+.4f} "
            f"(min {min(values):+.4f}, max {max(values):+.4f}); "
            f"higher than {BASELINE} in {better}/{len(values)} shapes"
        )
    (run_dir / "report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def parse_args(config: DatasetConfig) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=config.description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--grid", choices=("passing", "feasible"), default="passing")
    parser.add_argument("--max-features", nargs="+", default=[BASELINE, "sqrt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--bits", nargs="+", type=int, default=None)
    parser.add_argument(
        "--only", nargs="+", default=None, choices=[name for name, _s in config.screen.feature_sets()]
    )
    config.add_data_args(parser)
    parser.add_argument("--resume", type=Path, default=None, help="reuse a run directory")
    parser.add_argument("--report-only", action="store_true", help="with --resume: rebuild report only")
    args = parser.parse_args()
    if args.report_only and not args.resume:
        raise SystemExit("--report-only needs --resume <run dir>")
    for spec in args.max_features:
        parse_max_features(spec)
    if BASELINE not in args.max_features:
        raise SystemExit(f"--max-features must include the baseline {BASELINE}")
    config.validate_data_args(args)
    return args


def run_ablation(config: DatasetConfig) -> None:
    """CLI entrypoint for a dataset-specific max_features ablation script."""
    screen = config.screen
    args = parse_args(config)
    if args.resume:
        run_dir = args.resume
        if not run_dir.is_dir():
            raise SystemExit(f"{run_dir} is not a directory")
    else:
        OUTPUT_ROOT.mkdir(exist_ok=True)
        run_dir = screen.create_run_dir(OUTPUT_ROOT)
    log: Callable[[str], None] = screen.make_logger(run_dir)
    csv_path = run_dir / "ablation.csv"

    if args.report_only:
        build_report(config, run_dir, args, read_rows(csv_path))
        log(f"Report rebuilt: {run_dir / 'report.txt'}")
        return

    if not args.resume:
        screen.write_json(
            run_dir / "arguments.json",
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )

    columns, y_binary, family, splits = config.load_data(args, log)
    _release_memory(screen)

    specs_by_name = {name: specs for name, specs in screen.feature_sets()}
    jobs = build_jobs(config, args.grid, args.bits, args.only)
    rows = read_rows(csv_path)
    finished = done_keys(rows)
    total = len(jobs) * len(args.max_features) * len(args.seeds)
    log(
        f"grid={args.grid}: {len(jobs)} circuits x {len(args.max_features)} settings x "
        f"{len(args.seeds)} seeds = {total} fits ({len(finished)} already done)."
    )

    count = 0
    for feature_set in dict.fromkeys(job[0] for job in jobs):
        matrices = screen.scaled_matrices(columns, specs_by_name[feature_set], splits)
        for _name, trees, depth, n_bits in (j for j in jobs if j[0] == feature_set):
            for mf in args.max_features:
                for seed in args.seeds:
                    count += 1
                    label = f"{mf} s{seed} {feature_set}/trees{trees}_depth{depth}/q{n_bits}"
                    if (mf, seed, feature_set, trees, depth, n_bits) in finished:
                        log(f"[{count}/{total}] {label}: already done, skipping.")
                        continue
                    log(f"[{count}/{total}] {label}: fitting...")
                    produced = run_fit(
                        screen,
                        mf,
                        seed,
                        feature_set,
                        trees,
                        depth,
                        n_bits,
                        matrices,
                        y_binary,
                        family,
                        splits,
                        log,
                    )
                    append_csv(csv_path, produced)
                    for row in produced:
                        if not row.get("error") and row["split"] == "test":
                            log(
                                f"  test F1={float(row['attack_f1']):.4f} "
                                f"FPR={float(row['benign_fpr']):.4f}"
                            )
                    _release_memory(screen)
        del matrices
        _release_memory(screen)

    build_report(config, run_dir, args, read_rows(csv_path))
    log(f"Ablation complete. Read {run_dir / 'report.txt'}")
