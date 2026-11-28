# Dataset Onboarding & Refactoring Recipe for FHE Random Forests

This document captures the end-to-end workflow used on `cicunswnb15-models/` and replicated onto `cicids2018-kdd-models/`. Follow it to onboard a new network intrusion dataset (for example `5G-NIDD` or a new O-RAN flow export) or refactor an existing experiment into the standardized Concrete ML Random Forest pipeline.

---

## 1. Design Constraints That Drive Every Choice

Encrypted tree inference in **Zama Concrete ML (`1.9.0`)** behaves very differently from float scikit-learn:

1. **Tree depth dominates FHE latency.** A binary tree of depth $d$ evaluates $2^d - 1$ encrypted comparisons (`3`, `7`, `15`, `31` internal nodes at depths `2, 3, 4, 5`). On CPU, `3–4` trees at depth `5` typically exceed `1.1 s`, whereas depth `2–3` circuits stay under the `0.70 s` single-record inference budget. Always sweep **`TREES = (2, 3, 4, 5)`** and **`DEPTHS = (2, 3, 4, 5)`** (`16` shapes per feature set).
2. **Low-bit uniform quantization (`5–8` bits) punishes heavy tails and outliers.** Concrete ML quantizes each input feature uniformly across `[min, max]`. At `5` bits (`32` codes), a single extreme outlier or unlogged byte/rate column collapses `99%+` of traffic into code `0`. Features must be domain-cleaned and tail-compressed *before* `MinMaxScaler`.
3. **One-hot + SVD pipelines underperform compact domain features.** High-cardinality one-hot port encodings (`64k+` columns) followed by `TruncatedSVD` smear discrete protocol/port boundaries across dense linear combinations that shallow axis-aligned trees split poorly, while inflating memory and preprocessing time. Compact `4–7` column matrices beat `SVD-15..100` on both F1 and compile speed.
4. **Calibration set size governs `compile()` wall time and RAM.** Concrete ML's `model.compile(X_train)` traces and evaluates the circuit over `X_train` to bound accumulator bit widths. Passing `10M+` rows turns each compile into a `2+` hour job and risks exceeding the `20 GiB` host RAM cap; `~250k–1.2M` training rows keeps compilation to minutes per shallow forest.
5. **Target pass gates (`STATUS.md`):**
   - Clear test attack F1 `>= 0.70` and FHE simulation attack F1 `>= 0.70`.
   - Mean real-FHE inference latency (`server.run` alone over `100` stratified test records, excluding keygen, encrypt, and decrypt) `<= 0.70 s`.
   - For `--set 1` validation winners, refit clear validation/test F1 and benign FPR within `0.001` of the screen report.

---

## 2. Target Directory Structure

Create `<dataset>-models/` at the repository root with four tracked files (sharing [gpu_utils.py](file:///home/x0tok/ppml-5g-results/ppml-5g/cicids2018-kdd-models/gpu_utils.py) from `cicids2018-kdd-models/`):

```text
<dataset>-models/
├── FEATURES.md                # Feature audit, transforms, hypotheses, and protocol
├── screen_feature_sets.py     # Plaintext 128-shape grid + 8..5-bit quantized-clear sweep
├── compile_screen_fhe.py      # FHE circuit compile, simulation, and 100-record real timing
├── time_plaintext_models.py   # Single-record clear timing across all 256 quantized models
├── legacy/                    # (If refactoring) archived older scripts; leave old run dirs intact
├── screen_runs/<timestamp>/   # Generated on the dataset machine
├── fhe_runs/<timestamp>/      # Generated on the dataset machine
└── plaintext_runs/<timestamp>/# Generated on the dataset machine
```

Every run writes into a fresh microsecond-timestamped directory (`%Y%m%d_%H%M%S_%f`) and appends CSV/report rows after each model so an interrupted multi-hour job preserves all finished work.

---

## 3. Step-by-Step Workflow

### Step 1: Audit Raw Files, Scope, and Split Strategy

Before touching model code, profile the raw dataset (streaming in chunks if large):

1. **Check file schema consistency.** Multi-file exports often drift across days (e.g., `CSE-CIC-IDS-2018` has `84` columns on Tuesday including `Flow ID`/`Src IP`/`Src Port`/`Dst IP` and `80` columns on the other nine days, plus repeated mid-file `"Label"` header rows). Resolve column names via stripped, case-insensitive header lookup.
2. **Inventory every raw label and define scope.**
   - Map `Benign` to integer code `0` and each in-scope attack family to codes `1..K`.
   - Assign **whitespace-free canonical names** (`DDoS_HOIC`, `BruteForce_Web`, `SQL_Injection`) in `FAMILY_NAMES`. Both `report.txt` regex parsing (`Name=0.950`) and CSV headers (`recall_<Name>`) rely on identifier-safe names.
   - If an attack class is out of scope for the study (such as `Infilteration` in `CSE-CIC-IDS-2018`), **drop those rows explicitly**—never relabel them as benign.
   - Identify dominant vs. rare attack families. Binary F1 follows whichever `1–3` families make up `60%+` of attack volume, so pick `5–6` minority/critical families for `RECALL_NAMES` inline logging while recording all `K` family recalls in CSV outputs.
3. **Choose the ingestion and sampling budget.**
   - **`< ~1M` clean rows** (e.g. `CIC-UNSW-NB15`, `448k` rows): load needed columns directly.
   - **`> ~2M` clean rows** (e.g. `CSE-CIC-IDS-2018`, `16.2M` rows): stream CSVs in `200,000`-row chunks with `usecols` (reading only the `7` candidate columns + filter columns + `Label`), store valid rows as compact `float32` + `int8` arrays (`~29 bytes/row`, `< 500 MB` for `16M` rows), draw a deterministic stratified sample at `SEED = 0` (`DEFAULT_SAMPLE_ROWS = 2_000_000`, refusing `<= 0`), and free the full buffer with `release_memory()`.
4. **Split `60 / 20 / 20` (`train / validation / test`).**
   - Stratify on the multi-class `family` array (`0..K`, not just binary `0/1`) at `SEED = 0` so tiny attack families (`< 100` rows) appear proportionally in train, validation, and test.
   - Document clearly in `FEATURES.md` and `report.txt` whether the split is an optimistic row-split screen (for equal-footing feature/circuit comparison across datasets) or a session/time-block holdout.

---

### Step 2: Prune Dead, Leaky, Duplicate, and Corrupted Columns

Drop unusable columns *before* ranking features, and sanitize corrupted rows:

1. **Drop identifiers and timestamps:** `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Timestamp`, `uid`, `community_id`.
2. **Drop constant-zero and near-zero columns:** any column identically `0` (such as bulk-rate and backward URG/PSH flags in CICFlowMeter) or `> 95–99%` zero with binary AUC near `0.50` (`Active *`, `Idle *`, rare TCP flags).
3. **Drop exact duplicates:** verify pairwise equality on finite rows. Standard CICFlowMeter exports duplicate `Fwd Seg Size Avg == Fwd Pkt Len Mean`, `Bwd Seg Size Avg == Bwd Pkt Len Mean`, and often `Subflow Fwd/Bwd Pkts/Byts == Tot/TotLen Fwd/Bwd Pkts`, `Fwd PSH Flags == SYN Flag Cnt`, `ECE Flag Cnt == RST Flag Cnt`.
4. **Clean row-level numerical corruption:**
   - Coerce numeric columns with `pd.to_numeric(..., errors="coerce")` and replace `±inf` with `NaN` (`Flow Byts/s` and `Flow Pkts/s` divide by zero on `0`-duration flows).
   - Filter out negative durations and negative inter-arrival times (`Flow Duration >= 0`, `IAT >= 0`) caused by pcap clock skew—even **one** row at `-9.36e11` shifts `MinMaxScaler` so half of all quantized codes cover negative numbers.
   - Validate bounded fields such as `0 <= Dst Port <= 65535`.

---

### Step 3: Select and Engineer `4 Core + 3 Add-On` Features (`8` Matrices)

Structure the feature screen as a **4-column behavioral `CORE`** plus **allsubsets of 3 `ADDONS`** ($2^3 = 8$ feature sets: `core`, `core+a`, `core+b`, `core+c`, `core+a+b`, `core+a+c`, `core+b+c`, `core+a+b+c`).

#### 3.1 Evaluate Candidate Columns for Quantized Trees

For every surviving column, compute on a clean weighted or full sample:

- **Binary Mann–Whitney AUC** (folded to `[0.5, 1.0]`) *and* **per-family AUCs** against benign traffic.
  - *Crucial trap:* Do not discard a column solely on low binary AUC! In `CSE-CIC-IDS-2018`, `Flow Pkts/s` has binary AUC `0.541` because volumetric floods sit *above* benign (`480–10^6 pkts/s`) while slowloris/HTTP attacks sit *below* benign (`0.17–5.8 pkts/s` vs. benign `104 pkts/s`). Its per-family AUCs are `0.83–0.99`, and a depth-3 tree brackets benign with two cuts.
- **5-bit single-cut and two-cut stress F1/FPR:** transform the column, scale `[min, max] -> round(0..31)`, and check whether `32` uniform codes preserve class separation.
- **Pairwise Spearman rank correlation `|r|`** on `5,000` benign + `5,000` attack rows. Keep `|r|` below `~0.75` inside `CORE` so the four inputs represent distinct physical axes rather than four copies of flow duration.
- **Shallow 5-bit tree check (`depths 2, 3, 4, 5`):** test candidate 4-column tuples in a fast quantized CART prototype to confirm depth-3 F1 clears `0.70` and depth-5 F1 approaches `0.90`.

#### 3.2 Pick Simple, Leakage-Free Per-Column Transforms

Transforms must be stateless elementwise functions applied before fitting `MinMaxScaler` on `train`:

| Feature distribution | Recommended transform | Examples |
|---|---|---|
| Heavy-tailed non-negative rates, byte counts, IATs, durations, or `0..65535` ports | `log1p`: `np.log1p(np.clip(x, 0.0, None))` | `Bwd Packets/s`, `Flow Byts/s`, `Flow Pkts/s`, `TotLen Bwd Pkts`, `Fwd IAT Mean`, `Fwd IAT Min`, `Dst Port` |
| Small integer ratio with rare extreme tail outliers | `clipK`: `np.minimum(x, K)` (e.g. `clip6`) | `Down/Up Ratio` in `CIC-UNSW-NB15` (`0..6` plus seven rows at `400`) |
| Small discrete integers or linear socket constants where `log1p` crunches top codes together | `identity` (unchanged) | `FIN Flag Count`, `Fwd Seg Size Min`, `Bwd Init Win Bytes`, `Init Fwd Win Byts` |

Fit `MinMaxScaler()` on `stacked[splits["train"]]` only, and clip validation and test matrices with `np.clip(scaler.transform(...), 0.0, 1.0)` so out-of-range test values never exceed the circuit's `[0, 1]` quantization range.

#### 3.3 Separate Behavioral `CORE` from Fingerprint `ADDONS`

- **`CORE` (4 columns):** Pure traffic-dynamics axes—typically **(1) payload rate or volume**, **(2) backward/directional response volume or ratio**, **(3) packet rate**, and **(4) forward inter-arrival pacing**. No IP/port identifiers and no OS TCP header/window constants.
- **`ADDONS` (3 columns):** High-leverage fields that trees split on first because they encode testbed/OS/service fingerprints—such as **`Fwd Seg Size Min`** (`segment`), **`Init Fwd/Bwd Win Byts`** (`window`), **`Fwd Packet Length Mean`** (`length`), or **`log1p(Dst Port)`** (`port`). Sweeping all `7` add-on subsets beside `core` shows exactly how much F1 comes from generalizable flow behavior versus capture constants.

---

### Step 4: Write `FEATURES.md`

Before or alongside writing code, document the dataset contract in `<dataset>-models/FEATURES.md` following [cicunswnb15-models/FEATURES.md](file:///home/x0tok/ppml-5g-results/ppml-5g/cicunswnb15-models/FEATURES.md) and [cicids2018-kdd-models/FEATURES.md](file:///home/x0tok/ppml-5g-results/ppml-5g/cicids2018-kdd-models/FEATURES.md):

1. Bundle summary, row counts, excluded out-of-scope labels, and sampling rationale.
2. Table of all label codes (`0..K`), canonical names, raw labels, flow counts, and share of attacks.
3. Numbered **Experiment order (`1–8`)** from raw ingestion through FHE compilation and clear timing.
4. Summary table + per-column subsections for the `4` core columns and `3` add-ons (medians, binary & family AUCs, 5-bit stress check, Spearman correlations, and capture-constant caveats).
5. **Columns left out** table explaining why every other column group was dropped.
6. Output file inventory for all three scripts.

---

### Step 5: Implement the Three Scripts

Clone the three scripts from [cicids2018-kdd-models/](file:///home/x0tok/ppml-5g-results/ppml-5g/cicids2018-kdd-models) (for large multi-CSV datasets) or [cicunswnb15-models/](file:///home/x0tok/ppml-5g-results/ppml-5g/cicunswnb15-models) (for single-CSV datasets) and adapt only the dataset-specific constants and `load_frame()`:

1. **`screen_feature_sets.py`**
   - Constants to set: `SEED = 0`, `DEPTHS = (2, 3, 4, 5)`, `TREES = (2, 3, 4, 5)`, `BITS_HIGH = 8`, `BITS_LOW = 5`, `CORE`, `ADDONS`, `FAMILY_NAMES`, `RECALL_NAMES`.
   - Fits all `8 × 4 × 4 = 128` scikit-learn `RandomForestClassifier` models (`class_weight="balanced"`, `max_features=1.0`, `random_state=SEED`, `n_jobs=-1`), Streaming each validation row to `plaintext.csv`.
   - Picks one winner per feature set via `winner_key`: `(attack_f1, -benign_fpr, -n_estimators, -max_depth)`.
   - Scores winners on `test` (`plaintext_test.csv`), then refits each winner in Concrete ML `RandomForestClassifier(n_bits=b, ...)` for `b in (8, 7, 6, 5)` (`fhe="disable"`, written to `quantized.csv` and `report.txt`).
   - Supports `--plaintext-only` and `--quantize-from screen_runs/<timestamp>`.

2. **`compile_screen_fhe.py`**
   - Keep `FEATURE_SETS`, `RECALL_NAMES`, `ROW_RE`, and `RECALL_RE` synchronized with `screen_feature_sets.py`.
   - Auto-discover the latest completed `screen_runs/<timestamp>/report.txt` when `--source` is omitted (`resolve_source(None)`), and read `sample_rows` from `source.parent / "arguments.json"` so the refit split matches the screen run automatically.
   - Configure `MODEL_SETS`:
     - `1`: `("validation winners", None)` — the `8` winners from `report.txt`, choosing `n_bits` via validation `(f1, -fpr, -bits)` unless `--bits` is passed.
     - `2`: `("best depth <= 3 per feature set", BEST_SHALLOW)` — auto-selected from `source.parent / "plaintext.csv"` to target the `< 0.70 s` FHE latency regime (requires `--bits`).
     - `3`: `("remaining forests in the 128-model grid", REMAINING)` — the remaining `112` shapes (`grid - set1 - set2`, requires `--bits`).
     - `4`: `("all 128 forests", ALL)` — full grid sweep at a fixed `--bits` width.
     - Add `5: ("resume ...", ("from", feature_set, trees, depth))` whenever an interrupted multi-hour run needs to resume from a specific forest.
   - Import `compile_for_device` and `save_fhe_model` from `gpu_utils.py`, compile with `p_error = 0.01`, save each circuit under a unique slug `fhe/{feature_set}_trees{trees}_depth{depth}_q{n_bits}/{device}` (so multi-shape sets never overwrite earlier circuits), score `fhe="simulate"`, and time `100` shared stratified test records (`choose_indices(y_test, 100, SEED)`).

3. **`time_plaintext_models.py`**
   - Keep `parse_args()` free of heavy imports (`pandas`/`sklearn`) so `--help` works anywhere.
   - Fit all `256` quantized models (`128` shapes × `DEFAULT_BITS = (5, 8)`) at `SEED = 0` and time single-record `model.predict(single, fhe="disable")` (with `1` warmup call) on the **exact same `100` stratified test indices** (`choose_indices(y_test, args.records, screen.SEED)`), writing `results.csv` and `report.txt` incrementally under `plaintext_runs/<timestamp>/`.

---

### Step 6: Pre-Handoff Verification & Dataset-Machine Execution

Remember the workspace rule in [AGENTS.md](file:///home/x0tok/ppml-5g-results/ppml-5g/AGENTS.md): if the authoring workspace does not host the Concrete ML runtime, **do not install dependencies or execute full training runs locally**. Run lightweight static/invariant checks instead, then document the execution commands in [STATUS.md](file:///home/x0tok/ppml-5g-results/ppml-5g/STATUS.md):

1. **Local static & invariant checks:**
   - `ast.parse` every `.py` file and run `--help` on CLI entrypoints.
   - Verify `import_compile_helpers()` resolves `gpu_utils.py`.
   - Verify `FEATURE_SETS` matches `[name for name, _ in screen.feature_sets()]`.
   - Verify `len(all_shapes(TREES, DEPTHS)) == 128` and `set1 ∪ set2 ∪ set3 == set(all_shapes)` on a synthetic `report.txt` + `plaintext.csv`.
   - If raw CSV headers/labels are accessible, verify every required column and every raw `Label` string is mapped or explicitly skipped.

2. **Execution order on the dataset machine (always run from inside `<dataset>-models/`):**
   ```bash
   cd <dataset>-models

   # 1. Screen all 128 plaintext shapes + 8..5-bit quantized winners
   python screen_feature_sets.py

   # 2. Compile Set 1 (validation winners) and Set 2 (best depth <= 3 per feature set)
   python compile_screen_fhe.py --device auto
   python compile_screen_fhe.py --set 2 --bits 5 --device cpu

   # 3. Optional full-grid FHE sweeps (5-bit and 8-bit across all 128 shapes)
   python compile_screen_fhe.py --set 3 --bits 5 --device cpu
   python compile_screen_fhe.py --set 4 --bits 8 --device cpu

   # 4. Single-record clear inference baseline across all 256 quantized models
   python time_plaintext_models.py
   ```

3. **Record results in `STATUS.md`:** log the completed `<timestamp>` directories, wall-clock duration, passing forest shapes (`F1 >= 0.70` and `mean_inference_s <= 0.70 s`), simulation-vs-clear F1/FPR gaps, and any capture/holdout caveats.
