# AGENTS.md — PPML-5G

## What this is

FHE-based Random Forest classifiers for 5G/O-RAN network intrusion detection, built on [Zama Concrete ML](https://github.com/zama-ai/concrete-ml). Two model families train on public IDS datasets and compile to FHE circuits for encrypted inference.

## Agent environment

Training, FHE compilation, and inference run on another machine. This workspace does not have the dataset or the Concrete ML runtime. Do not install dependencies and do not run the experiment scripts. Change the script, document the command in `STATUS.md`, and leave execution to that machine.

## Setup

```bash
pip install -r requirements.txt        # Linux (includes CUDA deps)
pip install -r macos_requirements.txt   # macOS (no CUDA)

# Optional: GPU-accelerated Concrete FHE runtime (Linux + NVIDIA CUDA >= 11.8)
pip uninstall -y concrete-python
pip install -r requirements-gpu.txt
```

Pinned versions matter: `concrete-ml==1.9.0`, `numpy==1.26.4`. Do not upgrade these independently.

FHE device: `PPML_FHE_DEVICE=auto|cpu|cuda`, or `--device` on `compile_screen_fhe.py`. Default `auto` uses CUDA when the GPU Concrete wheel reports available+enabled; otherwise CPU.

## Running

**Feature-set screen, FHE circuit compilation, and clear inference timing** (run from inside each model directory — scripts use relative paths):

```bash
cd cicids2018-kdd-models && python screen_feature_sets.py
cd cicids2018-kdd-models && python compile_screen_fhe.py --device auto
cd cicids2018-kdd-models && python time_plaintext_models.py

cd cicunswnb15-models && python screen_feature_sets.py
cd cicunswnb15-models && python compile_screen_fhe.py --device auto
cd cicunswnb15-models && python time_plaintext_models.py

cd kdd99-models && python screen_feature_sets.py
cd kdd99-models && python compile_screen_fhe.py --device auto
cd kdd99-models && python time_plaintext_models.py

cd cicids2017-models && python screen_feature_sets.py
cd cicids2017-models && python compile_screen_fhe.py --device auto
cd cicids2017-models && python time_plaintext_models.py
```

FHE circuit compilation for deeper/larger forests can take hours across a full grid.

`cicids2018-kdd-models/`, `cicids2017-models/`, `cicunswnb15-models/`, and `kdd99-models/` follow the same three-script pipeline (`FEATURES.md`, `screen_feature_sets.py`, `compile_screen_fhe.py`, `time_plaintext_models.py`). Commands and pass rules are in `STATUS.md`. Superseded CIC-IDS-2018 scripts (`svd_model.py`, `qualified_fhe_benchmark.py`, etc.) live in `cicids2018-kdd-models/legacy/`.

## Datasets

Datasets are **not** in the repo (`*.csv` is gitignored). They must be downloaded separately:

| Model dir | Dataset | Download |
|---|---|---|
| `cicids2018-kdd-models/` | CSE-CIC-IDS-2018 | `aws s3 sync --no-sign-request s3://cse-cic-ids2018/ CIC-IDS-2018/` |
| `cicids2017-models/` | CIC-IDS-2017 | Download `MachineLearningCVE` (or `TrafficLabelling`) CSVs from https://www.unb.ca/cic/datasets/ids-2017.html into `CIC-IDS-2017/` |
| `cicunswnb15-models/` | CIC-UNSW-NB15 (2024) | `wget -r -np -nd -A "*.csv" http://cicresearch.ca/CICDataset/CIC-UNSW/` |

Training scripts expect data relative to each model directory (`CIC-IDS-2018/*.csv` in `cicids2018-kdd-models/`, `CIC-IDS-2017/**/*.csv` in `cicids2017-models/`, and `dataset/Data.csv` + `dataset/Label.csv` in `cicunswnb15-models/`).

## Architecture

- No package structure, no tests, no CI, no linter/formatter — each directory is a standalone experiment.
- `cicids2018-kdd-models/` is a **binary** classifier (benign/attack, `Infilteration` excluded) on CSE-CIC-IDS-2018 (`2,000,000`-row stratified sample, `seed = 0`). `screen_feature_sets.py` screens the 8 feature sets in `FEATURES.md` across trees `2, 3, 4, 5` and depths `2, 3, 4, 5` (`128` shapes) and quantizes winners at `8, 7, 6, 5` bits. `compile_screen_fhe.py` compiles forests and times 100 real FHE records. `time_plaintext_models.py` times clear inference on all `256` quantized models (`5` and `8` bits). `gpu_utils.py` stays at the root of `cicids2018-kdd-models/` and is shared across all model directories.
- `cicids2017-models/` is a **binary** classifier (benign/attack, all `14` attack families kept) on CIC-IDS-2017 (`2,000,000`-row stratified sample, `seed = 0`) using the same `8` feature sets (`Flow Bytes/s`, `Total Length of Bwd Packets`, `Flow Packets/s`, `Fwd IAT Min` + subsets of `min_seg_size_forward`, `Init_Win_bytes_forward`, `Destination Port`) and `128`-shape three-script pipeline.
- `cicunswnb15-models/` is a **binary** classifier (benign/attack) on CIC-UNSW-NB15 using the same three-script design across trees `3, 4, 5` and depths `3, 4, 5` (`72` shapes).
- `kdd99-models/` is a **binary** classifier (benign/attack) on the repo-root NSL-KDD split (`Train.txt` / `Test.txt`, `difficulty_level` dropped) using the same three-script design across trees `2, 3, 4, 5` and depths `2, 3, 4, 5` (`128` shapes; `Train.txt` split `75/25` for train/validation, official `Test.txt` held out as test).

## Gotchas

- **CWD matters.** All scripts use relative paths. Run scripts from inside the model directory.
- **20 GiB RAM cap on CSE-CIC-IDS-2018.** Do not pass `--sample-rows 0`; `screen_feature_sets.py` streams needed columns in chunks and stratified-samples `2,000,000` clean rows by default.
- **`*.pkl` is gitignored**, and legacy `.pkl`/SVD artifacts belong to the archived scripts in `cicids2018-kdd-models/legacy/`.
- Raw CSE-CIC-IDS-2018 CSVs use `Label` (with occasional repeated `"Label"` header rows mid-file and `Infilteration` spelling), handled automatically by `cicids2018-kdd-models/screen_feature_sets.py`.
- Raw CIC-IDS-2017 CSVs have leading spaces in headers, CP1252 `0x96` bytes in `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` (`Web Attack – ...`), trailing blank rows in `TrafficLabelling`, and negative int32 overflow values in `min_seg_size_forward`; all are cleaned automatically by `cicids2017-models/screen_feature_sets.py`.
- `Train.txt` and `Test.txt` at the repo root are the NSL-KDD (`KDDTrain+` / `KDDTest+`) data files used by `kdd99-models/`.
