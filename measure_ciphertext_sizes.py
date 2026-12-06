#!/usr/bin/env python3
"""Measure exact serialized TFHE ciphertext sizes (input & output) at model limits.

Run from the ppml-5g repository root on the benchmark machine (where
concrete-ml==1.9.0 is installed). This workspace does not execute the script.

    python measure_ciphertext_sizes.py
    python measure_ciphertext_sizes.py --mode all-saved
    python measure_ciphertext_sizes.py --compile-limits
    python measure_ciphertext_sizes.py --samples 5

Behavior:
  1. Auto-detects existing compiled CPU circuits (client.zip + server.zip)
     under cicids2017-models/, cicids2018-kdd-models/, cicunswnb15-models/,
     and kdd99-models/ for 5-bit and 8-bit models (excluding 6-bit/7-bit).
     In default `--mode limits`, selects only the boundary circuits spanning
     the minimum/maximum feature counts (4 vs. 7), tree counts (2 vs. 4/5),
     and distinct TFHE parameter sets (evaluation key sizes) across both
     PASS and FAIL regimes — typically completing in < 2 minutes.
  2. If no saved client.zip/server.zip artifacts exist on disk (or when
     `--compile-limits` is passed), compiles only the 8 exact NSL-KDD
     boundary circuits (using ../Train.txt and ../Test.txt via
     kdd99-models/screen_feature_sets.py, p_error=0.01, device='cpu',
     ~60 s/circuit) covering 4 vs. 7 features, min vs. max trees/depth,
     and 5-bit vs. 8-bit quantization.

Outputs are written to ciphertext_size_runs/<local timestamp>/:
  - report.txt   (human-readable table + paper-ready min/max & bandwidth summary)
  - results.csv  (exact byte counts for every measured circuit)
  - run.log      (timestamped execution log)
"""

from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
DATASET_DIRS = (
    "cicids2017-models",
    "cicids2018-kdd-models",
    "cicunswnb15-models",
    "kdd99-models",
)
VALID_BITS = (5, 8)
P_ERROR = 0.01
DEFAULT_SAMPLES = 5

# Boundary circuits compiled from NSL-KDD (Train.txt / Test.txt at repo root)
# when saved client.zip/server.zip artifacts are absent or --compile-limits is set.
# Covers:
#   - n_features: 4 (core) and 7 (core+host+srcport+login)
#   - n_bits:     5 and 8
#   - trees:      2 (min), 3/4/5 (PASS max & overall max)
#   - depth:      2/3 (PASS TFHE params: 29.61 MB q5, 46.52 MB q8) and
#                 5 (deep FAIL TFHE params: 37.30 MB q5, 54.82 MB q8)
NSLKDD_LIMIT_CONFIGS = (
    # (role, feature_set, n_estimators, max_depth, n_bits, expected_gate)
    ("q5_pass_min", "core", 2, 2, 5, "PASS"),
    ("q5_pass_max_feat_trees", "core+host+srcport+login", 5, 2, 5, "PASS"),
    ("q5_pass_max_feat_d3", "core+host+srcport+login", 3, 3, 5, "PASS"),
    ("q5_deep_max", "core+host+srcport+login", 5, 5, 5, "FAIL"),
    ("q8_pass_min", "core", 2, 2, 8, "PASS"),
    ("q8_pass_max", "core+host+srcport+login", 4, 2, 8, "PASS"),
    ("q8_deep_min_feat", "core", 5, 5, 8, "FAIL"),
    ("q8_deep_max", "core+host+srcport+login", 5, 5, 8, "FAIL"),
)

CSV_FIELDS = [
    "source",
    "role",
    "dataset",
    "run_id",
    "feature_set",
    "n_features",
    "n_estimators",
    "max_depth",
    "n_bits",
    "gate",
    "eval_key_bytes",
    "eval_key_mb",
    "input_ct_bytes_min",
    "input_ct_bytes_max",
    "input_ct_kb",
    "input_ct_kib",
    "input_ct_bytes_per_feature",
    "output_ct_bytes_min",
    "output_ct_bytes_max",
    "output_ct_kb",
    "output_ct_kib",
    "total_ct_bytes",
    "total_ct_kb",
    "base64_input_ct_bytes",
    "base64_output_ct_bytes",
    "base64_total_ct_kb",
    "client_zip_bytes",
    "server_zip_bytes",
    "keygen_s",
    "mean_encrypt_ms",
    "mean_inference_ms",
    "mean_decrypt_ms",
    "samples",
    "model_dir",
    "error",
]


def import_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module '{name}' from '{path}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_logger(run_dir: Path) -> Callable[[str], None]:
    log_path = run_dir / "run.log"

    def log(msg: str) -> None:
        ts = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return log


def feature_count(feature_set: str) -> int:
    if feature_set == "core":
        return 4
    return 4 + feature_set.count("+")


def b64_len(nbytes: int) -> int:
    return 4 * math.ceil(nbytes / 3)


def parse_run_log_index(run_log: Path) -> dict[tuple[str, int, int, int], dict]:
    """Extract gate and logged evaluation key size from a compile_screen_fhe run.log."""
    index: dict[tuple[str, int, int, int], dict] = {}
    if not run_log.is_file():
        return index
    cur: dict = {}
    with run_log.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.search(r"\] (\S+)/trees(\d+)_depth(\d+)/q(\d+):", line)
            if m and ("compiling" in line or "compiled in" in line):
                cur = {
                    "feature_set": m.group(1),
                    "n_estimators": int(m.group(2)),
                    "max_depth": int(m.group(3)),
                    "n_bits": int(m.group(4)),
                }
            m_key = re.search(r"Evaluation keys ready in [0-9.]+s \(([0-9,]+) bytes\)", line)
            if m_key and cur:
                cur["logged_eval_key_bytes"] = int(m_key.group(1).replace(",", ""))
            m_gate = re.search(r"gate=(PASS|FAIL)", line)
            if m_gate and cur:
                key = (
                    cur["feature_set"],
                    cur["n_estimators"],
                    cur["max_depth"],
                    cur["n_bits"],
                )
                index[key] = {
                    "gate": m_gate.group(1),
                    "logged_eval_key_bytes": cur.get("logged_eval_key_bytes"),
                }
                cur = {}
    return index


def parse_slug(slug: str) -> tuple[str, int, int, int] | None:
    m = re.match(r"^(.+)_trees(\d+)_depth(\d+)_q(\d+)$", slug)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))


def discover_saved_circuits(repo_root: Path) -> list[dict]:
    """Scan all dataset fhe_runs/*/fhe/**/cpu directories for client.zip + server.zip."""
    found: list[dict] = []
    for ds_name in DATASET_DIRS:
        fhe_runs_dir = repo_root / ds_name / "fhe_runs"
        if not fhe_runs_dir.is_dir():
            continue
        for run_dir in sorted(fhe_runs_dir.iterdir()):
            fhe_dir = run_dir / "fhe"
            if not fhe_dir.is_dir():
                continue
            log_index = parse_run_log_index(run_dir / "run.log")
            for model_slot in sorted(fhe_dir.iterdir()):
                cpu_dir = model_slot / "cpu"
                if not cpu_dir.is_dir():
                    continue
                client_zip = cpu_dir / "client.zip"
                server_zip = cpu_dir / "server.zip"
                if not (client_zip.is_file() and client_zip.stat().st_size > 0):
                    continue
                if not (server_zip.is_file() and server_zip.stat().st_size > 0):
                    continue

                meta: dict = {}
                meta_path = cpu_dir / "run_meta.json"
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                if meta and all(k in meta for k in ("feature_set", "n_estimators", "max_depth", "n_bits")):
                    fs = str(meta["feature_set"])
                    trees = int(meta["n_estimators"])
                    depth = int(meta["max_depth"])
                    bits = int(meta["n_bits"])
                else:
                    parsed = parse_slug(model_slot.name)
                    if parsed is None:
                        continue
                    fs, trees, depth, bits = parsed

                if bits not in VALID_BITS:
                    continue

                log_info = log_index.get((fs, trees, depth, bits), {})
                found.append(
                    {
                        "source": "saved_zip",
                        "dataset": ds_name,
                        "run_id": run_dir.name,
                        "feature_set": fs,
                        "n_features": feature_count(fs),
                        "n_estimators": trees,
                        "max_depth": depth,
                        "n_bits": bits,
                        "gate": log_info.get("gate", "UNKNOWN"),
                        "logged_eval_key_bytes": log_info.get("logged_eval_key_bytes"),
                        "model_dir": cpu_dir,
                    }
                )
    return found


def select_saved_limit_circuits(circuits: list[dict]) -> list[dict]:
    """Pick boundary circuits spanning min/max features, trees, and eval key sizes."""
    buckets: dict[tuple, list[dict]] = {}
    for rec in circuits:
        bucket_key = (rec["n_bits"], rec["gate"], rec["logged_eval_key_bytes"])
        buckets.setdefault(bucket_key, []).append(rec)

    chosen: dict[Path, dict] = {}
    for bucket_key in sorted(buckets, key=lambda x: (x[0], str(x[1]), x[2] or 0)):
        bits, gate, key_bytes = bucket_key
        items = buckets[bucket_key]
        kb_tag = f"{key_bytes / 1e6:.2f}MB" if key_bytes else "unkKey"
        selectors = [
            (
                f"q{bits}_{gate}_{kb_tag}_minFeat_minTrees",
                min(items, key=lambda r: (r["n_features"], r["n_estimators"], r["max_depth"], r["dataset"])),
            ),
            (
                f"q{bits}_{gate}_{kb_tag}_minFeat_maxTrees",
                max(items, key=lambda r: (-r["n_features"], r["n_estimators"], r["max_depth"])),
            ),
            (
                f"q{bits}_{gate}_{kb_tag}_maxFeat_minTrees",
                min(items, key=lambda r: (-r["n_features"], r["n_estimators"], r["max_depth"], r["dataset"])),
            ),
            (
                f"q{bits}_{gate}_{kb_tag}_maxFeat_maxTrees",
                max(items, key=lambda r: (r["n_features"], r["n_estimators"], r["max_depth"])),
            ),
        ]
        for role, item in selectors:
            path = item["model_dir"]
            if path not in chosen:
                entry = dict(item)
                entry["role"] = role
                chosen[path] = entry
    return list(chosen.values())


def measure_saved_dir(
    model_dir: Path,
    sample_rows: np.ndarray,
    log: Callable[[str], None],
) -> dict:
    """Load FHEModelClient/Server and record exact serialized byte lengths."""
    from concrete import fhe
    from concrete.ml.deployment import FHEModelClient, FHEModelServer

    model_text = str(model_dir)
    client_zip = model_dir / "client.zip"
    server_zip = model_dir / "server.zip"
    client_zip_bytes = client_zip.stat().st_size if client_zip.is_file() else 0
    server_zip_bytes = server_zip.stat().st_size if server_zip.is_file() else 0

    server = FHEModelServer(model_text)
    server.load()
    client = FHEModelClient(model_text)

    t0 = time.perf_counter()
    serialized_keys = client.get_serialized_evaluation_keys()
    keygen_s = time.perf_counter() - t0
    eval_key_bytes = len(serialized_keys)
    evaluation_keys = fhe.EvaluationKeys.deserialize(serialized_keys)
    del serialized_keys

    in_sizes: list[int] = []
    out_sizes: list[int] = []
    enc_ms: list[float] = []
    inf_ms: list[float] = []
    dec_ms: list[float] = []

    n_samples = int(len(sample_rows))
    for idx in range(n_samples):
        single = np.ascontiguousarray(sample_rows[idx : idx + 1], dtype=np.float64)

        t0 = time.perf_counter()
        encrypted_input = client.quantize_encrypt_serialize(single)
        enc_ms.append((time.perf_counter() - t0) * 1000.0)
        in_sizes.append(len(encrypted_input))

        t0 = time.perf_counter()
        encrypted_output = server.run(encrypted_input, evaluation_keys)
        inf_ms.append((time.perf_counter() - t0) * 1000.0)
        out_sizes.append(len(encrypted_output))

        t0 = time.perf_counter()
        decrypted = client.deserialize_decrypt_dequantize(encrypted_output)
        dec_ms.append((time.perf_counter() - t0) * 1000.0)

        # Verify actual base64 payload lengths on first sample for sanity
        if idx == 0:
            assert len(base64.b64encode(encrypted_input)) == b64_len(len(encrypted_input))
            assert len(base64.b64encode(encrypted_output)) == b64_len(len(encrypted_output))

        del encrypted_input, encrypted_output, decrypted

    del server, client, evaluation_keys

    in_min, in_max = min(in_sizes), max(in_sizes)
    out_min, out_max = min(out_sizes), max(out_sizes)
    n_feat = int(sample_rows.shape[1])

    log(
        f"  eval_key={eval_key_bytes:,} B ({eval_key_bytes / 1e6:.2f} MB) | "
        f"input_ct={in_min:,}..{in_max:,} B ({in_max / 1000:.2f} KB, {in_max / 1024:.2f} KiB) | "
        f"output_ct={out_min:,}..{out_max:,} B ({out_max / 1000:.2f} KB, {out_max / 1024:.2f} KiB) | "
        f"enc={sum(enc_ms)/n_samples:.2f} ms, inf={sum(inf_ms)/n_samples:.1f} ms, dec={sum(dec_ms)/n_samples:.2f} ms"
    )

    return {
        "eval_key_bytes": eval_key_bytes,
        "eval_key_mb": round(eval_key_bytes / 1e6, 3),
        "input_ct_bytes_min": in_min,
        "input_ct_bytes_max": in_max,
        "input_ct_kb": round(in_max / 1000.0, 3),
        "input_ct_kib": round(in_max / 1024.0, 3),
        "input_ct_bytes_per_feature": round(in_max / n_feat, 2),
        "output_ct_bytes_min": out_min,
        "output_ct_bytes_max": out_max,
        "output_ct_kb": round(out_max / 1000.0, 3),
        "output_ct_kib": round(out_max / 1024.0, 3),
        "total_ct_bytes": in_max + out_max,
        "total_ct_kb": round((in_max + out_max) / 1000.0, 3),
        "base64_input_ct_bytes": b64_len(in_max),
        "base64_output_ct_bytes": b64_len(out_max),
        "base64_total_ct_kb": round((b64_len(in_max) + b64_len(out_max)) / 1000.0, 3),
        "client_zip_bytes": client_zip_bytes,
        "server_zip_bytes": server_zip_bytes,
        "keygen_s": round(keygen_s, 3),
        "mean_encrypt_ms": round(sum(enc_ms) / n_samples, 3),
        "mean_inference_ms": round(sum(inf_ms) / n_samples, 2),
        "mean_decrypt_ms": round(sum(dec_ms) / n_samples, 3),
        "samples": n_samples,
    }


def make_synthetic_rows(n_samples: int, n_features: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    rows = rng.uniform(0.0, 1.0, size=(n_samples, n_features)).astype(np.float64)
    if n_samples >= 2:
        rows[0, :] = 0.0
        rows[1, :] = 1.0
    return rows


def run_saved_mode(
    circuits: list[dict],
    n_samples: int,
    release_memory: Callable[[], None],
    log: Callable[[str], None],
) -> list[dict]:
    rows: list[dict] = []
    total = len(circuits)
    for i, item in enumerate(circuits, start=1):
        label = (
            f"[{i}/{total}] {item['dataset']} {item['feature_set']} "
            f"t={item['n_estimators']} d={item['max_depth']} q{item['n_bits']} "
            f"gate={item['gate']} ({item.get('role', 'saved')})"
        )
        log(f"Measuring saved circuit {label}")
        record = {
            "source": "saved_zip",
            "role": item.get("role", "saved"),
            "dataset": item["dataset"],
            "run_id": item["run_id"],
            "feature_set": item["feature_set"],
            "n_features": item["n_features"],
            "n_estimators": item["n_estimators"],
            "max_depth": item["max_depth"],
            "n_bits": item["n_bits"],
            "gate": item["gate"],
            "model_dir": str(item["model_dir"]),
            "error": "",
        }
        try:
            sample_rows = make_synthetic_rows(n_samples, item["n_features"])
            metrics = measure_saved_dir(item["model_dir"], sample_rows, log)
            record.update(metrics)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            log(f"  ERROR: {record['error']}")
            log(traceback.format_exc().rstrip())
        rows.append(record)
        release_memory()
    return rows


def run_compile_limits_mode(
    n_samples: int,
    keep_compiled: bool,
    run_dir: Path,
    log: Callable[[str], None],
) -> list[dict]:
    """Compile the 8 exact NSL-KDD boundary circuits and measure serialized ciphertext sizes."""
    gpu_utils = import_module_from_path(
        "gpu_utils", REPO_ROOT / "cicids2018-kdd-models" / "gpu_utils.py"
    )
    kdd_screen = import_module_from_path(
        "kdd_screen", REPO_ROOT / "kdd99-models" / "screen_feature_sets.py"
    )

    train_path = REPO_ROOT / "Train.txt"
    test_path = REPO_ROOT / "Test.txt"
    if not train_path.is_file() or not test_path.is_file():
        raise SystemExit(
            f"NSL-KDD files not found at '{train_path}' and '{test_path}'. "
            "Run this script from the ppml-5g repository root."
        )

    log("Loading NSL-KDD Train.txt / Test.txt for boundary compilation...")
    frame, family, n_train = kdd_screen.load_frame(train_path, test_path, log=log)
    splits = kdd_screen.split_indices(family, n_train)
    columns = kdd_screen.transformed_columns(frame)
    y_binary = (family > 0).astype(np.int8)
    del frame
    gpu_utils.release_memory()

    spec_map = dict(kdd_screen.feature_sets())
    matrices_cache: dict[str, dict[str, np.ndarray]] = {}

    rows: list[dict] = []
    total = len(NSLKDD_LIMIT_CONFIGS)
    for i, (role, fs, trees, depth, bits, expected_gate) in enumerate(NSLKDD_LIMIT_CONFIGS, start=1):
        n_feat = feature_count(fs)
        log(
            f"[{i}/{total}] Compiling NSL-KDD boundary circuit: role={role} "
            f"fs={fs} (n_feat={n_feat}) t={trees} d={depth} q{bits} (expected {expected_gate})"
        )
        record = {
            "source": "compiled_nslkdd",
            "role": role,
            "dataset": "kdd99-models",
            "run_id": run_dir.name,
            "feature_set": fs,
            "n_features": n_feat,
            "n_estimators": trees,
            "max_depth": depth,
            "n_bits": bits,
            "gate": expected_gate,
            "model_dir": "",
            "error": "",
        }
        tmp_dir: Path | None = None
        try:
            if fs not in matrices_cache:
                matrices_cache[fs] = kdd_screen.scaled_matrices(columns, spec_map[fs], splits)
            matrices = matrices_cache[fs]

            model = kdd_screen.forest(trees, depth, bits)
            t0 = time.perf_counter()
            model.fit(matrices["train"], y_binary[splits["train"]])
            log(f"  fit in {time.perf_counter() - t0:.2f}s on {len(matrices['train']):,} rows")

            t0 = time.perf_counter()
            _, device = gpu_utils.compile_for_device(
                model,
                matrices["train"],
                device="cpu",
                log_fn=log,
                p_error=P_ERROR,
            )
            log(f"  compiled in {time.perf_counter() - t0:.1f}s on device={device}")

            if keep_compiled:
                save_dir = run_dir / "fhe" / f"{fs}_trees{trees}_depth{depth}_q{bits}" / device
            else:
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"ppml_ct_{role}_"))
                save_dir = tmp_dir / device

            gpu_utils.save_fhe_model(
                str(save_dir),
                model,
                device,
                meta={
                    "role": role,
                    "feature_set": fs,
                    "n_estimators": trees,
                    "max_depth": depth,
                    "n_bits": bits,
                    "p_error": P_ERROR,
                    "compiled_device": device,
                },
            )
            record["model_dir"] = str(save_dir) if keep_compiled else "<temp-cleaned>"
            del model
            gpu_utils.release_memory()

            sample_rows = np.ascontiguousarray(matrices["test"][:n_samples], dtype=np.float64)
            metrics = measure_saved_dir(save_dir, sample_rows, log)
            record.update(metrics)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            log(f"  ERROR: {record['error']}")
            log(traceback.format_exc().rstrip())
        finally:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            gpu_utils.release_memory()

        rows.append(record)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_group(label: str, items: list[dict]) -> list[str]:
    if not items:
        return [f"  {label}: (no circuits)"]
    in_min = min(r["input_ct_bytes_min"] for r in items)
    in_max = max(r["input_ct_bytes_max"] for r in items)
    out_min = min(r["output_ct_bytes_min"] for r in items)
    out_max = max(r["output_ct_bytes_max"] for r in items)
    tot_min = min(r["total_ct_bytes"] for r in items)
    tot_max = max(r["total_ct_bytes"] for r in items)
    key_min = min(r["eval_key_bytes"] for r in items)
    key_max = max(r["eval_key_bytes"] for r in items)
    b64_tot_min = min(b64_len(r["input_ct_bytes_min"]) + b64_len(r["output_ct_bytes_min"]) for r in items)
    b64_tot_max = max(b64_len(r["input_ct_bytes_max"]) + b64_len(r["output_ct_bytes_max"]) for r in items)

    lines = [
        f"  {label} (n={len(items)}):",
        f"    Eval key        : {key_min:,} .. {key_max:,} B  ({key_min/1e6:.2f} .. {key_max/1e6:.2f} MB)",
        f"    Input CT        : {in_min:,} .. {in_max:,} B  ({in_min/1000:.2f} .. {in_max/1000:.2f} KB | {in_min/1024:.2f} .. {in_max/1024:.2f} KiB)",
        f"    Output CT       : {out_min:,} .. {out_max:,} B  ({out_min/1000:.2f} .. {out_max/1000:.2f} KB | {out_min/1024:.2f} .. {out_max/1024:.2f} KiB)",
        f"    Total CT (in+out): {tot_min:,} .. {tot_max:,} B  ({tot_min/1000:.2f} .. {tot_max/1000:.2f} KB | {tot_min/1024:.2f} .. {tot_max/1024:.2f} KiB)",
        f"    Base64 CT (in+out): {b64_tot_min:,} .. {b64_tot_max:,} B  ({b64_tot_min/1000:.2f} .. {b64_tot_max/1000:.2f} KB)",
    ]
    return lines


def write_report(path: Path, rows: list[dict], mode_note: str) -> None:
    ok = [r for r in rows if not r.get("error")]
    lines = [
        "PPML-5G — Serialized TFHE Ciphertext Size Limits Report",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Mode: {mode_note}",
        f"Measured circuits: {len(ok)} succeeded, {len(rows) - len(ok)} failed",
        "",
        "=" * 118,
        "1. PER-CIRCUIT MEASUREMENTS (EXACT BYTES & DECIMAL KB)",
        "=" * 118,
        (
            f"{'Bits':>4} {'Gate':<5} {'Feat':>4} {'T':>2} {'D':>2} "
            f"{'EvalKey(MB)':>11} {'InCT(B)':>10} {'InCT(KB)':>9} "
            f"{'OutCT(B)':>10} {'OutCT(KB)':>9} {'Tot(KB)':>8} {'B64Tot(KB)':>10}  Dataset / Role"
        ),
        "-" * 118,
    ]
    for r in sorted(ok, key=lambda x: (x["n_bits"], x["gate"], x["n_features"], x["n_estimators"], x["max_depth"])):
        in_note = "" if r["input_ct_bytes_min"] == r["input_ct_bytes_max"] else "*"
        out_note = "" if r["output_ct_bytes_min"] == r["output_ct_bytes_max"] else "*"
        lines.append(
            f"{r['n_bits']:>4d} {r['gate']:<5s} {r['n_features']:>4d} {r['n_estimators']:>2d} {r['max_depth']:>2d} "
            f"{r['eval_key_mb']:>11.2f} {r['input_ct_bytes_max']:>9,d}{in_note:<1} {r['input_ct_kb']:>9.2f} "
            f"{r['output_ct_bytes_max']:>9,d}{out_note:<1} {r['output_ct_kb']:>9.2f} "
            f"{r['total_ct_kb']:>8.2f} {r['base64_total_ct_kb']:>10.2f}  "
            f"{r['dataset']}/{r['feature_set']} [{r['role']}]"
        )
    lines.append("(* indicates min != max across tested samples; inspect results.csv for exact min/max)")

    lines.extend(["", "=" * 118, "2. LIMIT SUMMARIES (MIN .. MAX)", "=" * 118])
    pass_5 = [r for r in ok if r["n_bits"] == 5 and r["gate"] == "PASS"]
    pass_8 = [r for r in ok if r["n_bits"] == 8 and r["gate"] == "PASS"]
    pass_all = [r for r in ok if r["gate"] == "PASS"]
    all_5 = [r for r in ok if r["n_bits"] == 5]
    all_8 = [r for r in ok if r["n_bits"] == 8]

    lines.extend(summarize_group("PASS 5-bit", pass_5))
    lines.extend(summarize_group("PASS 8-bit", pass_8))
    lines.extend(summarize_group("PASS combined (5-bit & 8-bit)", pass_all))
    lines.extend(summarize_group("All measured 5-bit (incl. depth-5)", all_5))
    lines.extend(summarize_group("All measured 8-bit (incl. depth-5)", all_8))
    lines.extend(summarize_group("All measured combined", ok))

    if pass_all:
        in_lo = min(r["input_ct_bytes_min"] for r in pass_all)
        in_hi = max(r["input_ct_bytes_max"] for r in pass_all)
        tot_lo = min(r["total_ct_bytes"] for r in pass_all)
        tot_hi = max(r["total_ct_bytes"] for r in pass_all)
        b64_in_hi = b64_len(in_hi)
        lines.extend(
            [
                "",
                "=" * 118,
                "3. DERIVED TRANSPORT / SDL BANDWIDTH (USING PASSING CIPHERTEXT LIMITS)",
                "=" * 118,
                "  Paper single-instance CPU throughput range: 1.43 .. 3.61 flows/s",
                f"  Input CT only (A1-EI -> SDL), raw binary:",
                f"    @ 1.43 flows/s: {in_lo * 1.43 / 1000:.2f} .. {in_hi * 1.43 / 1000:.2f} KB/s  ({in_lo * 1.43 * 8 / 1e6:.3f} .. {in_hi * 1.43 * 8 / 1e6:.3f} Mbps)",
                f"    @ 3.61 flows/s: {in_lo * 3.61 / 1000:.2f} .. {in_hi * 3.61 / 1000:.2f} KB/s  ({in_lo * 3.61 * 8 / 1e6:.3f} .. {in_hi * 3.61 * 8 / 1e6:.3f} Mbps)",
                f"    @ 1,000 flows/s (horizontal UPF scale): {in_lo * 1000 / 1e6:.2f} .. {in_hi * 1000 / 1e6:.2f} MB/s  ({in_lo * 1000 * 8 / 1e6:.1f} .. {in_hi * 1000 * 8 / 1e6:.1f} Mbps)",
                f"    @ 1,000 flows/s (base64 over REST/JSON): {b64_len(in_lo) * 1000 / 1e6:.2f} .. {b64_in_hi * 1000 / 1e6:.2f} MB/s  ({b64_len(in_lo) * 1000 * 8 / 1e6:.1f} .. {b64_in_hi * 1000 * 8 / 1e6:.1f} Mbps)",
                f"  Total SDL write+read payload (input CT + output CT per flow), raw binary:",
                f"    @ 1.43 .. 3.61 flows/s: {tot_lo * 1.43 / 1000:.2f} .. {tot_hi * 3.61 / 1000:.2f} KB/s  ({tot_lo * 1.43 * 8 / 1e6:.3f} .. {tot_hi * 3.61 * 8 / 1e6:.3f} Mbps)",
            ]
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure exact serialized TFHE input/output ciphertext sizes at model limits."
    )
    parser.add_argument(
        "--mode",
        choices=("limits", "all-saved"),
        default="limits",
        help="When saved client.zip/server.zip files exist: measure boundary 'limits' (default) or 'all-saved'.",
    )
    parser.add_argument(
        "--compile-limits",
        action="store_true",
        help="Skip scanning saved zips and compile the 8 exact NSL-KDD boundary circuits directly.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"Number of records to encrypt/run/decrypt per circuit (default: {DEFAULT_SAMPLES}).",
    )
    parser.add_argument(
        "--keep-compiled",
        action="store_true",
        help="In --compile-limits mode, retain compiled client.zip/server.zip under the run directory.",
    )
    parser.add_argument(
        "--memory-gb",
        type=float,
        default=None,
        help="Optional host RAM cap in GiB (passed to gpu_utils.apply_memory_limit; 0 disables).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ts = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = REPO_ROOT / "ciphertext_size_runs" / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    log = make_logger(run_dir)

    gpu_utils = import_module_from_path(
        "gpu_utils", REPO_ROOT / "cicids2018-kdd-models" / "gpu_utils.py"
    )
    gpu_utils.apply_memory_limit(args.memory_gb, log_fn=log)

    log(f"New ciphertext-size run directory: {run_dir}")

    saved: list[dict] = []
    if not args.compile_limits:
        saved = discover_saved_circuits(REPO_ROOT)
        log(f"Discovered {len(saved)} saved 5-bit/8-bit CPU circuits (with client.zip + server.zip).")

    if saved and not args.compile_limits:
        selected = saved if args.mode == "all-saved" else select_saved_limit_circuits(saved)
        mode_note = f"saved_zip ({args.mode}: {len(selected)} of {len(saved)} saved 5-bit/8-bit CPU circuits)"
        log(f"Running {mode_note}")
        rows = run_saved_mode(selected, args.samples, gpu_utils.release_memory, log)
    else:
        if not args.compile_limits:
            log("No saved client.zip/server.zip artifacts found on disk; falling back to NSL-KDD limit compilation.")
        mode_note = f"compiled_nslkdd (8 exact boundary circuits, p_error={P_ERROR}, device=cpu)"
        log(f"Running {mode_note}")
        rows = run_compile_limits_mode(args.samples, args.keep_compiled, run_dir, log)

    csv_path = run_dir / "results.csv"
    report_path = run_dir / "report.txt"
    write_csv(csv_path, rows)
    write_report(report_path, rows, mode_note)
    log(f"Wrote {csv_path} and {report_path}")
    print("\n" + report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
