# PPML-5G: Comprehensive Evaluation Report on FHE Random Forest Intrusion Detection

**Date:** 2026-12-06  
**Scope:** Latest standardized three-script FHE Random Forest benchmark results across **CIC-IDS-2017**, **CSE-CIC-IDS-2018**, **CIC-UNSW-NB15**, and **NSL-KDD (KDD99)** (`netslab-5g-oran-idd` excluded).  
**Runtime:** Zama Concrete ML `1.9.0`, CPU TFHE (`p_error = 0.01`), `seed = 0`.

---

## 1. Executive Summary

Across four public network intrusion detection benchmarks, **431 unique compiled FHE Random Forest circuits** (`234` @ 5-bit, `194` @ 8-bit, `3` @ 7-bit) (backed by **456 plaintext screen fits**, **256 quantized bit-width sweep evaluations**, and **912 single-record clear-inference timing benchmarks** — 100% complete across all four datasets) were evaluated against a unified deployment gate:

- **Clear Test Attack F1 ≥ 0.70**
- **Full-Test FHE Simulation Attack F1 ≥ 0.70**
- **Mean Real FHE Inference Latency (`server.run` on 100 shared stratified test records, CPU) ≤ 0.70 s**

**All four datasets now produce passing CPU FHE Random Forest models** (**94 passing circuits total** across the 431 compiled models: `73` @ 5-bit, `21` @ 8-bit):

| Dataset | Split Protocol (Train / Val / Test) | Unique FHE Circuits Compiled | Passing FHE Models (5-bit / 8-bit) | Best Passing Model (by FHE Sim F1) | Fastest Passing Model | Peak Unconstrained FHE Model (Depth 5) | Plaintext Timing Run |
|---|---|---:|---:|---|---|---|---|
| **CIC-IDS-2017** | Optimistic 60/20/20 row split (`1.2M / 400k / 400k`; all 14 attack families) | 50 *(25 @ 5b, 25 @ 8b)* | **8** (`8 / 0`) | `core+seg+win+port` t=4, d=3, 5b: **F1 0.7173**, FPR 17.89%, **0.6565 s** | `core+seg+port` t=3, d=3, 5b: F1 0.7121, FPR 17.57%, **0.5498 s** | `core+seg+win+port` t=5, d=5, 5b: **F1 0.8821**, FPR 6.01%, 3.0024 s | Complete (`256/256`) |
| **CSE-CIC-IDS-2018** | Optimistic 60/20/20 row split (`1.2M / 400k / 400k`; 13 families, `Infilteration` excluded) | 90 *(65 @ 5b, 25 @ 8b)* | **4** (`4 / 0`) | `core+port` t=3, d=3, 5b: **F1 0.7354**, FPR 11.31%, **0.6809 s** | `core+port` t=2, d=3, 5b: F1 0.7152, FPR 10.57%, **0.4842 s** | `core` t=4, d=5, 8b: **F1 0.8839**, FPR 3.24%, 4.9017 s *(5b peak: `+win+port` 0.8753 @ 3.14 s)* | Complete (`256/256`) |
| **CIC-UNSW-NB15** | Optimistic 60/20/20 row split (`268.7k / 89.6k / 89.6k`; all 9 attack families) | 147 *(72 @ 5b, 3 @ 7b, 72 @ 8b)* | **15** (`15 / 0`) | `core+len+seg+win` t=4, d=3, 5b: **F1 0.9248**, FPR 3.90%, **0.6054 s** | `core+seg+win` t=3, d=3, 5b: F1 0.9221, FPR 3.97%, **0.5088 s** | `core+seg+win` t=5, d=5, 7b: **F1 0.9477**, FPR 2.68%, 3.1438 s *(5b peak: `+seg` 0.9474 @ 2.03 s)* | Complete (`144/144`) |
| **NSL-KDD (KDD99)** | **Strict unseen-attack holdout** (`94.5k / 31.5k / 22.5k`; 17 novel test subtypes) | 144 *(72 @ 5b, 72 @ 8b)* | **67** (`46 / 21`) | `core+srcp+login` t=4, d=2, 8b: **F1 0.7951**, FPR 9.11%, **0.6922 s** *(5b best: `+host+login` t=3, d=3, F1 **0.7839**, FPR **3.72%**, 0.6799 s)* | `core+host+login` t=2, d=2, 5b: F1 0.7174, FPR 3.35%, **0.2769 s** | `core+host` t=4, d=5, 5b: **F1 0.7978**, FPR 3.23%, 3.0657 s | Complete (`256/256`) |

### Headline Takeaways

1. **5-bit shallow forests (`depth = 2–3`, `trees = 3–4`) are the clear CPU FHE deployment sweet spot.** Across all datasets, 8-bit circuits run **1.62×–2.09× slower** (per-dataset median) than identical 5-bit shapes and suffer noticeably larger TFHE simulation noise drops. Only `NSL-KDD` passes the 0.70 s gate at 8 bits (exclusively at `depth = 2`), while `CIC-IDS-2017`, `CIC-UNSW-NB15`, and `CSE-CIC-IDS-2018` pass `0` models at 8 bits. The `CIC-IDS-2017` 8-bit set 5 run (`25/25`, now complete) confirms this: its fastest circuit takes `0.7875 s` and every depth-3 circuit takes `0.79–1.41 s`.
2. **2-tree ensembles are structurally fragile to TFHE noise (`p_error = 0.01`).** Without majority-vote redundancy, a single Programmable Bootstrapping (PBS) error in one tree flips the binary prediction. Mean Simulation−Clear ΔF1 drops to **−0.0162** (worst **−0.0512**) at 5-bit and **−0.0362** (worst **−0.1200**) at 8-bit for `t = 2`, whereas `t = 3` and `t = 4` suppress mean ΔF1 by **4×–15×** (`−0.0041` and `−0.0011` at 5-bit).
3. **Encrypted inference (`server.run`) accounts for 98%–99.8% of per-record latency and incurs a 766×–34,631× slowdown over plaintext (`1,010×–2,580×` across all 94 passing circuits).** Client-side encryption (`3.2–4.6 ms`) and decryption (`1.3–2.3 ms`) are negligible; clear quantized inference is remarkably flat at `0.255–0.412 ms` (median `0.273 ms`) across all `912` timed models. Meanwhile, circuit compile time scales strictly linearly with training-set calibration size at **~0.63 ms per training row** (`~60 s` for NSL-KDD, `~169 s` for CIC-UNSW-NB15, `~753–760 s` for 1.2M-row CIC-IDS-2017/2018), nearly independent of forest depth or tree count.
4. **Feature-set fingerprints vs. behavioral cores differ sharply by benchmark.** On `CIC-IDS-2017` and `CSE-CIC-IDS-2018`, **100% of passing FHE models require `Destination Port` (`port`)** to clear `F1 ≥ 0.70` at depth 3. By contrast, pure behavioral `core` passes comfortably on both `CIC-UNSW-NB15` (**F1 0.8887**, `0.6052 s`, FPR 5.83%) and `NSL-KDD` (**F1 0.7488** @ 5-bit `0.3028 s`, or **0.7862** @ 8-bit `0.6209 s`).
5. **Aggregate binary F1 hides critical operational FPR and minority-family blind spots.** Passing `CIC-IDS-2017` models carry a **17.6%–18.1% benign false-positive rate** (and `0.000` `Infiltration` recall), while passing `CSE-CIC-IDS-2018` models carry **10.6%–11.4% FPR** with weak `DoS_Slowloris` (`0.17–0.19`) and `0.000` `DDoS_LOIC_UDP` recall. On `NSL-KDD`'s realistic unseen-attack test set, validation F1 (`0.96–0.98`) drops by **−0.15 to −0.24** on `Test.txt` primarily due to unseen `R2L` (`0.05–0.26` recall) and `U2R` (`0.06–0.15` recall) subtypes.

---

## 2. Unified Methodology, Gate Criteria & Run Inventory

### 2.1 Standardized Three-Script Pipeline

Every dataset follows the identical three-stage experimental protocol (`seed = 0`, `class_weight="balanced"`, `max_features=1.0`, `MinMaxScaler` fit on `train` only with `validation`/`test` clipped to `[0, 1]`):

1. **Feature-Set & Shape Screen (`screen_feature_sets.py`)**: Sweeps `8` feature matrices (a 4-column behavioral `core` plus all `7` non-empty subsets of `3` dataset-specific add-ons) across all `(trees, depth)` shapes (`2..5 × 2..5 = 128` shapes for CIC-IDS-2017, CSE-CIC-IDS-2018, and NSL-KDD; `3..5 × 3..5 = 72` shapes for CIC-UNSW-NB15). Validation attack F1 selects the winning shape per feature set (ties broken by lower benign FPR, fewer trees, shallower depth); each winner is then refit in Concrete ML at `8, 7, 6, 5` bits in clear mode (`fhe="disable"`).
2. **FHE Compilation, Simulation & Real Timing (`compile_screen_fhe.py`)**: Compiles candidate forests on CPU (`p_error = 0.01`), verifies clear test score reproduction against the screen report (within `0.001` for winners), evaluates **every test row** under `fhe="simulate"`, and times **100 shared stratified test records** under real encrypted execution (`encrypt`, `server.run`, `decrypt`), reporting one-time `keygen_seconds` separately.
   - **Set definitions:** `set 1` = 8 validation winners; `set 2` = best shallow forest per feature set; `set 3` = remaining shapes; `set 4` = entire grid; `set 5` (in CIC-IDS-2017/2018 and NSL-KDD) = 8 validation winners plus all latency-feasible candidates (`val F1 ≥ 0.70` and `trees × 2^depth ≤ 32` leaves, deduplicated). *(In CIC-UNSW-NB15, `set 5` was used to resume and finish the remaining 58 8-bit shapes after `set 4` stopped at 14.)*
3. **Plaintext Single-Record Timing (`time_plaintext_models.py`)**: Fits every `(feature_set, trees, depth)` shape at `5` and `8` bits (`144` models on CIC-UNSW-NB15; `256` each on CIC-IDS-2017, CSE-CIC-IDS-2018, and NSL-KDD — `912` models total) and times 100 single-record clear inferences (`fhe="disable"`, 1 warmup) on the exact same 100 test rows to quantify exact FHE slowdown ratios.

### 2.2 Inventory of Latest Completed Runs

| Dataset | Stage | Run Directory | Wall Clock (−03) | Scope / Bit Width | Models | Gate PASS |
|---|---|---|---|---|---:|---:|
| **CIC-IDS-2017** | Screen | `cicids2017-models/screen_runs/20261202_161629_643711/` | 2026-12-02 16:16–16:25 | 128 shapes + 32 quant | 128 / 32 | — |
| **CIC-IDS-2017** | FHE | `cicids2017-models/fhe_runs/20261202_162747_641889/` | 2026-12-02 16:27 → 12-03 08:40 | Set 5, 5-bit CPU | 25 | **8 / 25** |
| **CIC-IDS-2017** | FHE | `cicids2017-models/fhe_runs/20261203_181407_445332/` | 2026-12-03 18:14 → *(see `report.txt`)* | Set 5, 8-bit CPU | 25 | 0 / 25 |
| **CIC-IDS-2017** | Plaintext | `cicids2017-models/plaintext_runs/20261204_000218_268889/` | 2026-12-04 00:02–00:19 | All 128 shapes × {5, 8}-bit | 256 | — |
| **CSE-CIC-IDS-2018** | Screen | `cicids2018-kdd-models/screen_runs/20261128_135323_012712/` | 2026-11-28 13:53–14:02 | 128 shapes + 32 quant | 128 / 32 | — |
| **CSE-CIC-IDS-2018** | FHE | `cicids2018-kdd-models/fhe_runs/20261128_140534_212050/` | 2026-11-28 14:05 → 11-29 22:18 | Set 4 (partial), 5-bit CPU | 49 | 0 / 49 |
| **CSE-CIC-IDS-2018** | FHE | `cicids2018-kdd-models/fhe_runs/20261129_223029_092601/` | 2026-11-29 22:30 → 11-30 14:50 | Set 5, 5-bit CPU | 25 | **4 / 25** |
| **CSE-CIC-IDS-2018** | FHE | `cicids2018-kdd-models/fhe_runs/20261130_155434_081999/` | 2026-11-30 15:54 → 12-01 08:51 | Set 5, 8-bit CPU | 25 | 0 / 25 |
| **CSE-CIC-IDS-2018** | Plaintext | `cicids2018-kdd-models/plaintext_runs/20261204_002319_178750/` | 2026-12-04 00:23–00:42 | All 128 shapes × {5, 8}-bit | 256 | — |
| **CIC-UNSW-NB15** | Screen | `cicunswnb15-models/screen_runs/20261120_125444_465319/` | 2026-11-20 12:54–12:55 | 72 shapes + 32 quant | 72 / 32 | — |
| **CIC-UNSW-NB15** | FHE | `cicunswnb15-models/fhe_runs/20261120_150220_660821/` | 2026-11-20 15:02–16:50 | Set 1, val-rule bits (5/7/8b) | 8 | 0 / 8 |
| **CIC-UNSW-NB15** | FHE | `cicunswnb15-models/fhe_runs/20261120_225308_898919/` | 2026-11-20 22:53 → 11-21 00:24 | Set 1, 5-bit CPU | 8 | 0 / 8 |
| **CIC-UNSW-NB15** | FHE | `cicunswnb15-models/fhe_runs/20261121_214929_955570/` | 2026-11-21 21:49–23:06 | Set 2, 5-bit CPU | 8 | **4 / 8** |
| **CIC-UNSW-NB15** | FHE | `cicunswnb15-models/fhe_runs/20261122_010337_007840/` | 2026-11-22 01:03–10:42 | Set 3, 5-bit CPU *(completes 72/72)* | 56 | **11 / 56** |
| **CIC-UNSW-NB15** | FHE | `cicunswnb15-models/fhe_runs/20261122_174542_799875/` | 2026-11-22 17:45–20:31 | Set 4 (partial), 8-bit CPU | 14 | 0 / 14 |
| **CIC-UNSW-NB15** | FHE | `cicunswnb15-models/fhe_runs/20261125_232828_021840/` | 2026-11-25 23:28 → 11-26 11:30 | Set 5 (rem. 58), 8-bit CPU *(completes 72/72)* | 58 | 0 / 58 |
| **CIC-UNSW-NB15** | Plaintext | `cicunswnb15-models/plaintext_runs/20261128_002653_694171/` | 2026-11-28 00:26–00:28 | All 72 shapes × {5, 8}-bit | 144 | — |
| **NSL-KDD** | Screen | `kdd99-models/screen_runs/20261201_135420_178641/` | 2026-12-01 13:54–13:54 | 128 shapes + 32 quant | 128 / 32 | — |
| **NSL-KDD** | FHE | `kdd99-models/fhe_runs/20261201_135510_851374/` | 2026-12-01 13:55–18:28 | Set 5, 5-bit CPU | 72 | **46 / 72** |
| **NSL-KDD** | FHE | `kdd99-models/fhe_runs/20261201_234537_467406/` | 2026-12-01 23:45 → 12-02 05:22 | Set 5, 8-bit CPU | 72 | **21 / 72** |
| **NSL-KDD** | Plaintext | `kdd99-models/plaintext_runs/20261202_104520_127486/` | 2026-12-02 10:45–10:46 | All 128 shapes × {5, 8}-bit | 256 | — |

> **Methodological Caveat:** `CIC-IDS-2017`, `CSE-CIC-IDS-2018`, and `CIC-UNSW-NB15` use stratified 60/20/20 **row splits** so all attack families appear in train/val/test for an apples-to-apples screen of feature sets and FHE forest shapes. Because flows from the same capture day or attack session can appear in both train and test, their scores are **optimistic upper bounds** rather than session-disjoint deployment proof. `NSL-KDD` is the sole benchmark evaluated on an official out-of-distribution holdout (`Test.txt`, containing 17 novel attack subtypes absent from `Train.txt`).

---

## 3. Cross-Dataset Comparative Analysis

### 3.1 Accuracy–Latency Pareto Frontier & Deployment Gate

![Cross-Dataset FHE Pareto Frontier](assets/01_cross_dataset_pareto.png)

Examining the joint `(latency, FHE simulation F1)` space across all 431 compiled models reveals two sharply different regimes:

- **High-margin passing benchmarks (`CIC-UNSW-NB15` and `NSL-KDD`):**
  - On `CIC-UNSW-NB15`, shallow 5-bit forests (`depth = 3`, `t = 3–4`) already capture `97.5%` of the unconstrained depth-5 ceiling (`0.9248` passing at `0.6054 s` vs. `0.9477` peak at `3.1438 s` — only a `−0.023` F1 sacrifice for a **5.2× speedup**).
  - On `NSL-KDD`, the gap between the best passing circuit and the unconstrained ceiling is effectively **zero** (`0.7951` passing at `0.6922 s` vs. `0.7978` peak at `3.0657 s` — just `−0.0027` F1 for a **4.4× speedup**!). Depth-2 and depth-3 trees generalize nearly as well as depth-5 trees on `Test.txt` because deeper trees overfit `Train.txt` attack signatures.
- **Steep depth-penalty benchmarks (`CIC-IDS-2017` and `CSE-CIC-IDS-2018`):**
  - Both UNB CICFlowMeter multi-day captures exhibit a steep accuracy cliff between `depth = 3` (the maximum depth that fits under `0.70 s` on CPU) and `depth = 5`.
  - On `CIC-IDS-2017`, passing depth-3 models top out at **0.7173** (`0.6565 s`), whereas depth-5 reaches **0.8821** (`3.0024 s`) — a **+0.165 F1** gap across `4.6×` more latency. Notably, `t = 2, d = 4` sits right outside the gate at `0.715–0.730 s` with FHE sim F1 `0.787–0.795` — just **15–30 ms** over the 0.70 s cutoff.
  - On `CSE-CIC-IDS-2018`, passing depth-3 models top out at **0.7354** (`0.6809 s`), whereas depth-5 reaches **0.8753** (5-bit, `3.1380 s`) and **0.8839** (8-bit `core`, `4.9017 s`) — a **+0.14 to +0.15 F1** gap.

### 3.2 FHE Latency Scaling, Execution Overhead & Compile-Time Law

![Latency Scaling and Execution Overhead](assets/02_latency_scaling_and_overhead.png)

Real encrypted execution across all 431 compiled circuits exposes four crisp systems laws:

1. **Latency scales linearly with active leaf capacity (`trees × 2^depth`), with dataset-dependent pruning slopes.** At `trees × 2^depth = 32` (`t=4, d=3` or `t=2, d=4`), 5-bit CPU latency clusters tightly around `0.60–0.95 s`. Notice why `CIC-UNSW-NB15` (`t=4, d=3, 5b`: mean `0.629 s`) and `CIC-IDS-2017` (`0.663 s`) clear the 0.70 s gate at `t=4, d=3` while `CSE-CIC-IDS-2018` (`0.823 s`) and `NSL-KDD` (`0.825 s`) miss it: `CIC-UNSW-NB15` and `CIC-IDS-2017` feature pure early-terminating leaves (e.g., `segment == 32` or `port` splits) that reduce the number of active TFHE comparison nodes compiled into the circuit.
2. **8-bit quantization imposes a 1.62×–2.09× latency multiplier (per-dataset median)** over identical 5-bit forest shapes (`CIC-IDS-2017`: median **2.09×**, range `1.78×–3.31×`; `CSE-CIC-IDS-2018`: median **1.62×**, range `1.27×–1.73×`; `NSL-KDD`: median **1.64×**, range `1.41×–1.78×`; `CIC-UNSW-NB15`: median **1.94×**, range `1.63×–2.18×`).
3. **Encrypt, decrypt, and keygen are negligible relative to `server.run`.** Across all 431 circuits:
   - **Encrypt:** `3.23–4.59 ms` (median `3.59 ms`)
   - **Decrypt:** `1.34–2.26 ms` (median `1.53 ms`)
   - **One-time keygen:** `1.50–1.98 s` (5-bit) and `2.06–2.55 s` (8-bit)
   - **Plaintext clear inference (`fhe="disable"`):** `0.255–0.412 ms` (median **`0.273 ms`** across all **`912` timed models** spanning all four datasets: `0.275 ms` CIC-IDS-2017, `0.271 ms` CSE-CIC-IDS-2018, `0.273 ms` CIC-UNSW-NB15, `0.274 ms` NSL-KDD) — invariant to dataset size, feature count, forest shape, and bit width because Concrete ML clear single-record execution is Python-dispatch bound.
   - **Resulting FHE-over-plaintext slowdown across all `428` matched 5-bit & 8-bit FHE models:** **`766×–16,259×`** at 5-bit (`n = 234`, median **`3,048×`**) and **`1,602×–34,631×`** at 8-bit (`n = 194`, median **`5,272×`**), with all `94` passing FHE circuits sitting tightly inside **`1,010×–2,580×`**:
     - `CIC-IDS-2017`: 5-bit `1,355×–11,676×` (median `2,591×`; passing `1,952×–2,418×`), 8-bit `2,813×–34,631×` (median `5,387×`; the `34,631×` outlier is `core+seg+win+port` t=5, d=5, `9.94 s`)
     - `CSE-CIC-IDS-2018`: 5-bit `766×–16,259×` (median `3,471×`; passing `1,788×–2,569×`), 8-bit `2,956×–18,780×` (median `5,858×`)
     - `CIC-UNSW-NB15`: 5-bit `1,859×–9,740×` (median `4,138×`; passing `1,859×–2,570×`), 8-bit `3,211×–20,016×` (median `7,591×`)
     - `NSL-KDD`: 5-bit `1,010×–13,475×` (median `1,874×`; passing `1,010×–2,463×`), 8-bit `1,602×–21,969×` (median `3,080×`; passing `1,602×–2,580×`)

![Encrypted-Over-Plaintext Inference Slowdown Across All Four Datasets](assets/09_plaintext_vs_fhe_slowdown.png)
4. **Circuit compile time is governed strictly by calibration row count (`~0.63 ms / training row`), not forest size:**

| Dataset | Calibration (`train`) Rows | Mean Compile Time | Min – Max Compile Time | Compile Cost per Train Row |
|---|---:|---:|---:|---:|
| **NSL-KDD** | 94,479 | **60.0 s** | 58.9 – 61.8 s | **0.635 ms/row** |
| **CIC-UNSW-NB15** | 268,749 | **169.4 s** | 166.1 – 174.1 s | **0.630 ms/row** |
| **CSE-CIC-IDS-2018** | 1,200,000 | **753.0 s** | 740.6 – 774.2 s | **0.627 ms/row** |
| **CIC-IDS-2017** | 1,200,000 | **759.8 s** *(50 circuits: 25 @ 5b, 25 @ 8b)* | 747.9 – 776.6 s | **0.633 ms/row** |

Because Concrete ML passes the entire `train` matrix to `compile(X_train)` for bit-width bound tracing, compiling a 2-tree depth-2 forest on 1.2M rows takes nearly the exact same `~12.6 minutes` as compiling a 5-tree depth-5 forest. Subsampling the calibration inputset (separate from fitting) would cut compile time by 10×–50× in future engineering passes.

### 3.3 TFHE Approximation Noise (`p_error = 0.01`): 2-Tree Fragility & 5-Bit vs. 8-Bit Paradox

![TFHE Noise Fragility and 5-Bit vs 8-Bit Trade-Off](assets/03_fhe_noise_and_bitwidth.png)

Comparing `fhe="simulate"` against `fhe="disable"` on the exact same test rows across all 431 compiled circuits yields one of the most actionable findings of this study:

| Ensemble Size | 5-Bit Count | 5-Bit Mean ΔF1 | 5-Bit Worst ΔF1 | 8-Bit Count | 8-Bit Mean ΔF1 | 8-Bit Worst ΔF1 |
|---|---:|---:|---:|---:|---:|---:|
| **2 Trees** | 58 | **−0.0162** | −0.0512 | 51 | **−0.0416** | **−0.1200** |
| **3 Trees** | 64 | **−0.0041** | −0.0210 | 53 | **−0.0122** | −0.0378 |
| **4 Trees** | 64 | **−0.0011** | −0.0182 | 54 | **−0.0065** | −0.0321 |
| **5 Trees** | 48 | **−0.0008** | −0.0204 | 36 | **−0.0044** | −0.0238 |

- **Why 2-tree ensembles collapse under FHE noise:** Every Concrete ML TFHE circuit compiles with a per-PBS error probability `p_error = 0.01`. In a `t = 2` forest, both trees contribute equally to the summed leaf logits with zero majority-vote margin; when a single tree experiences a PBS wraparound error, the prediction flips. On `CSE-CIC-IDS-2018`, `core+port` (`t=2, d=5, 8b`) loses **−0.1200 F1** (`21,910 / 400,000 = 5.48%` label disagreements); on `CIC-IDS-2017`, `core+segment+port` (`t=2, d=5, 5b`) loses **−0.0498 F1** (`2.94%` disagreements). Moving to `t = 3` or `t = 4` cuts mean simulation loss by **75%–93%** at 5-bit and **71%–84%** at 8-bit.
- **The 5-bit vs. 8-bit paradox:** Across 194 paired `(feature_set, trees, depth)` shapes compiled at both 5 and 8 bits:
  - On **CIC-IDS-2017** (`25` pairs): 8-bit is **2.09× slower** (median) with **no accuracy payoff**. Clear F1 barely moves (`+0.0046` mean, up to `+0.0719` on `core+segment` t=5, d=5), but 8-bit simulation noise lowers FHE simulation F1 on almost every shape (median `8b − 5b = −0.0145`, mean `−0.0136`, worst `−0.0479`). All 25 miss the latency gate.
  - On **CIC-UNSW-NB15** (`72` pairs): 8-bit is **1.94× slower** (median) and achieves **LOWER FHE simulation F1** on nearly every shape (median `8b − 5b = −0.0038`, mean `−0.0047`, worst `−0.0178`) because 8-bit simulation noise (`−0.0099` mean) erases its tiny `+0.0017` clear quantization advantage!
  - On **CSE-CIC-IDS-2018** (`25` pairs): 8-bit improves clear F1 substantially (`+0.0682` mean, up to `+0.2077` when `port` is absent), but 8-bit simulation noise (`−0.0586` mean vs. `−0.0184` at 5-bit) claws back more than half of that gain (median `8b − 5b` sim F1 is actually **−0.0045**!) while pushing every model well above `0.70 s`.
  - On **NSL-KDD** (`72` pairs): 8-bit is the sole case where 8-bit improves passing FHE simulation F1 (`+0.0340` median gain across depth-2 shapes, pushing `core+srcport+login` t=4, d=2 to `0.7951` at `0.6922 s`), but at the cost of **2.5× higher benign FPR** (`9.1%` vs. `3.7%` at 5-bit).

### 3.4 Feature-Set Ablation, Quantization Sensitivity & Forest Grid Geometry

![Feature-Set Ablation and Quantization Sweep](assets/04_feature_set_and_quantization.png)

![Plaintext Screen Grid Heatmaps](assets/05_grid_heatmaps_plaintext.png)

The full 456-model plaintext screen grids and 8→5-bit quantization sweeps expose four dataset-specific structural behaviors:

1. **Depth dominates tree count in plaintext validation (`max_features=1.0`).** As Chart 5 shows, validation F1 is almost completely constant across `t = 2, 3, 4, 5` for a fixed depth, jumping strictly with depth (`d=2 → d=3 → d=4 → d=5`). Thus, tree count in FHE serves primarily as a **TFHE noise-suppression mechanism** (`t = 3–4` beats `t = 2` in encrypted simulation even when their plaintext scores are identical).
2. **`Destination Port` is the shallow-tree crutch on CIC-IDS-2017 and CSE-CIC-IDS-2018.** Without `port`, depth-3 validation F1 stalls at `0.609` (`core`) to `0.663` (`core+segment`) on CIC-IDS-2017 and `0.627` (`core`) on CSE-CIC-IDS-2018 — below the `0.70` gate. Adding `log1p(Destination Port)` lifts depth-3 F1 immediately to `0.720` (CIC-IDS-2017) and `0.743` (CSE-CIC-IDS-2018), unlocking all 12 passing FHE circuits across both datasets.
3. **Quantization can act as a regularizer — in opposite ways.**
   - On `CSE-CIC-IDS-2018`, 6–8-bit quantization **beats unquantized float trees by +0.08 to +0.11 F1** whenever `Init Fwd Win Byts` (`window`) is present (`core+segment+window`: float `0.8220` → 8-bit **`0.9326`**), because uniform binning coalesces slight jitter around discrete OS/attacker TCP window constants (`26883`, `32738`, `65535`). Dropping to 5 bits (`32` bins) collapses those adjacent window constants (`0.9326 → 0.7249`) unless `port` is also present.
   - On `NSL-KDD`, **5-bit quantization outperforms both float and 8-bit on `Test.txt`** for 6 of 8 feature sets (`core+host`: float `0.7704`, 8-bit `0.7625`, **5-bit `0.8078`** — `+0.0374` above float!), because coarser thresholds overfit less to `Train.txt` and generalize better to unseen attack subtypes.
4. **Capture-constant vs. behavioral separation on `CIC-UNSW-NB15`.** Adding `Fwd Seg Size Min` (`segment`, where value `32` covers `81.4%` of benign flows and `0%` of attacks) produces a perfectly bit-width-invariant F1 plateau (`0.9484` at float, 8, 7, 6, and 5 bits). Crucially, pure behavioral `core` (`Bwd Packets/s`, `Down/Up Ratio`, `Fwd IAT Mean`, `FIN Flag Count`) still reaches `0.9052` (float) / `0.8952` (5-bit) at depth 5 and `0.8887` passing FHE at depth 3.

### 3.5 Per-Attack-Family Recall Blind Spots & Operational Benign FPR

![Per-Attack-Family Recall Profiles](assets/06_family_recall_profiles.png)

![Validation vs Test Generalization and Passing Model FPR](assets/07_nslkdd_generalization_and_fpr.png)

Two deployment-critical insights emerge from Charts 6 and 7:

1. **Operational Benign FPR separates deployable models from alert-storm models.** While all 94 passing models clear `F1 ≥ 0.70`, their benign false-positive rates span a **6× range**:
   - **Low alert fatigue (`≤ 5%` FPR):** `NSL-KDD` 5-bit passing models (`2.83%–4.05%` FPR, best `0.7839` F1 @ `3.72%` FPR) and `CIC-UNSW-NB15` add-on passing models (`3.90%–4.61%` FPR, best `0.9248` F1 @ `3.90%` FPR; pure `core` sits just above at `5.83%–5.93%`).
   - **Moderate FPR (`8.5%–11.4%`):** `NSL-KDD` 8-bit depth-2 models (`8.50%–11.06%` FPR) and `CSE-CIC-IDS-2018` passing models (`10.55%–11.35%` FPR).
   - **High alert fatigue (`17.6%–18.1%`):** All 8 passing `CIC-IDS-2017` depth-3 models flag ~1 in 6 benign flows as attacks — acceptable only as a coarse first-stage encrypted filter, not as an autonomous blocker.
2. **Severe minority-family blind spots persist under shallow FHE depth constraints:**
   - **CIC-IDS-2017:** Passing depth-3 models detect `FTP_Patator` (`0.99–1.00`), `WebAttack_BruteForce` (`0.99–1.00`), and `WebAttack_XSS` (`0.98–1.00`), but achieve only `0.35–0.38` on `Bot`, `0.48–0.53` on `DoS_Slowloris`, and `0.000` on `Infiltration` (`36` raw rows). Paradoxically, unconstrained depth-5 models with `segment` achieve `0.882` F1 and `0.99` `DoS_Slowloris` recall, **but drop `Bot` recall to `0.000`** because depth-5 splits optimize the `92.9%` volumetric majority (`DoS_Hulk`, `PortScan`, `DDoS`).
   - **CSE-CIC-IDS-2018:** Passing depth-3 `core+port` models detect `BruteForce_XSS` (`1.000`) and `SQL_Injection` (`0.50–1.00`), but achieve only `0.48–0.51` on `Bot`, `0.17–0.19` on `DoS_Slowloris`, `0.40–0.47` on `BruteForce_Web`, and `0.000` on `DDoS_LOIC_UDP`. Unconstrained depth-5 models restore `Bot` (`0.92–0.96`) and `DoS_Slowloris` (`0.89`), though `DDoS_LOIC_UDP` remains effectively undetected (`0.000` in clear).
   - **CIC-UNSW-NB15:** The strongest uniform recall profile — even the fast `0.52 s` pure behavioral `core` passing model achieves `≥ 0.956` FHE simulation recall on **all five rare families** (`Shellcode 0.990`, `Reconnaissance 0.968`, `Analysis 0.987`, `Backdoor 0.956`, `Worms 1.000`), and the best passing model (`+len+seg+win`) reaches `0.987–1.000` across every family.
   - **NSL-KDD:** Strong `DoS` (`0.75–0.84`) and `Probe` (`0.86–0.99`) generalization to `Test.txt`, but severe misses on unseen `R2L` (`0.045–0.061` at 5-bit; lifted **5× to `0.257`** by 8-bit `d=2` at the cost of `9.1%` FPR) and `U2R` (`0.060–0.149`).

---

## 4. Dataset-by-Dataset Detailed Results

### 4.1 CIC-IDS-2017 (`cicids2017-models/`)

- **Dataset & Preprocessing:** `2,830,743` raw flows across 8 daily `MachineLearningCVE` CSVs (`3,034` invalid/negative-overflow rows dropped, including negative `min_seg_size_forward` int32 overflows) → `2,827,709` clean rows → deterministic `2,000,000`-row stratified sample (`80.30%` benign, `19.70%` attack across all 14 families; `DoS_Hulk`, `PortScan`, `DDoS` = `92.9%` of attacks), split `60/20/20` (`1,200,000 / 400,000 / 400,000`).
- **Features:** `core` = `Flow Bytes/s` (`log1p`), `Total Length of Bwd Packets` (`log1p`), `Flow Packets/s` (`log1p`), `Fwd IAT Min` (`log1p`); add-ons = `min_seg_size_forward` (`segment`), `Init_Win_bytes_forward` (`window`), `Destination Port` (`port`, `log1p`).

#### Plaintext & Quantized Screen Winners (`screen_runs/20261202_161629_643711`)

| Feature Set | Winner Shape | Float Val F1 | Float Test F1 | Float FPR | q8 Test F1 | q7 Test F1 | q6 Test F1 | q5 Test F1 | Val-Rule Bits | Test `Bot` Recall (Float / q5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core` | t=3, d=5 | 0.7836 | 0.7841 | 12.22% | 0.7827 | 0.7813 | 0.7822 | 0.7724 | 6 | 0.368 / 0.606 |
| `core+segment` | t=5, d=5 | 0.8846 | 0.8841 | 5.38% | 0.8821 | 0.8267 | 0.8173 | 0.8102 | 8 | 0.000 / 0.238 |
| `core+window` | t=4, d=4 | 0.6798 | 0.6806 | 21.30% | 0.6668 | 0.7151 | 0.7119 | 0.6850 | 7 | 0.375 / 0.375 |
| `core+port` | t=3, d=5 | 0.8606 | 0.8619 | 7.25% | 0.8609 | 0.8591 | 0.8532 | 0.8573 | 8 | 0.354 / 0.365 |
| `core+segment+window` | t=4, d=4 | 0.6798 | 0.6806 | 21.30% | 0.6668 | 0.7235 | 0.7211 | 0.7103 | 7 | 0.375 / 0.007 |
| `core+segment+port` | t=2, d=5 | **0.8871** | **0.8878** | 5.91% | **0.8875** | 0.8870 | 0.8824 | 0.8848 | 8 | 0.000 / 0.000 |
| `core+window+port` | t=5, d=5 | 0.8757 | 0.8765 | 6.71% | 0.8706 | 0.8665 | 0.8615 | 0.8585 | 8 | 0.253 / 0.365 |
| `core+segment+window+port` | t=5, d=5 | 0.8788 | 0.8794 | 6.51% | 0.8739 | 0.8724 | 0.8674 | **0.8853** | 5 | 0.000 / 0.000 |

#### FHE Results — 5-Bit (`fhe_runs/20261202_162747_641889`, Set 5, 5-Bit CPU — 8/25 PASS; Plaintext `20261204_000218`: 256/256)

All **8 passing models** (all `depth = 3`, `trees ∈ {3, 4}`, `5-bit`, all requiring `port`) plus top unconstrained & near-miss models:

| Feature Set | Shape | Bits | Gate | Clear F1 | Sim F1 | ΔF1 | Sim FPR | Infer (s) | E2E (s) | Clear (ms) | Slowdown | Real Dis. | `Bot` | `Slowloris` | `FTP_Pat` | `WebBF` | `XSS` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core+seg+win+port` | t=4, d=3 | 5 | **PASS** | 0.7196 | **0.7173** | −0.0023 | 17.89% | 0.6565 | 0.6617 | 0.283 | 2,320× | 9/100 | 0.372 | 0.499 | 0.998 | 0.986 | 1.000 |
| `core+seg+port` | t=4, d=3 | 5 | **PASS** | 0.7196 | 0.7169 | −0.0027 | 17.89% | 0.6697 | 0.6748 | 0.279 | 2,400× | 5/100 | 0.375 | 0.490 | 0.999 | 0.991 | 1.000 |
| `core+win+port` | t=4, d=3 | 5 | **PASS** | 0.7177 | 0.7149 | −0.0028 | 18.08% | 0.6624 | 0.6676 | 0.277 | 2,391× | 7/100 | 0.375 | 0.494 | 0.998 | 1.000 | 1.000 |
| `core+port` | t=4, d=3 | 5 | **PASS** | 0.7177 | 0.7145 | −0.0032 | 18.09% | 0.6626 | 0.6677 | 0.274 | 2,418× | 3/100 | 0.372 | 0.484 | 0.997 | 0.995 | 0.989 |
| `core+seg+port` | t=3, d=3 | 5 | **PASS** | 0.7196 | 0.7121 | −0.0075 | **17.57%** | **0.5498** | **0.5548** | 0.277 | 1,985× | 3/100 | 0.365 | 0.529 | 0.996 | 0.995 | 0.978 |
| `core+seg+win+port` | t=3, d=3 | 5 | **PASS** | 0.7196 | 0.7117 | −0.0079 | 17.59% | 0.5523 | 0.5574 | 0.283 | **1,952×** | 3/100 | 0.350 | 0.515 | 0.994 | 1.000 | 1.000 |
| `core+port` | t=3, d=3 | 5 | **PASS** | 0.7177 | 0.7093 | −0.0085 | 17.83% | 0.5631 | 0.5681 | 0.272 | 2,070× | 4/100 | 0.354 | 0.521 | 0.993 | 0.991 | 0.989 |
| `core+win+port` | t=3, d=3 | 5 | **PASS** | 0.7177 | 0.7087 | −0.0090 | 17.88% | 0.5533 | 0.5583 | 0.279 | 1,983× | 7/100 | 0.347 | 0.498 | 0.998 | 0.986 | 1.000 |
| *`core+seg+port` (near-miss)* | t=2, d=4 | 5 | FAIL *(lat)* | 0.8315 | 0.7951 | −0.0365 | 9.10% | 0.7229 | 0.7281 | 0.275 | 2,629× | 2/100 | 0.350 | 0.945 | 0.910 | 0.873 | 0.870 |
| *`core+seg+win+port` (peak)* | t=5, d=5 | 5 | FAIL *(lat)* | **0.8853** | **0.8821** | −0.0031 | **6.01%** | 3.0024 | 3.0079 | 0.289 | 10,389× | 1/100 | 0.000 | 0.991 | 0.996 | 0.986 | 1.000 |

**Key Observations:**
- Adding `window` alone (`core+window`, `core+segment+window`) actually degrades plaintext/8-bit performance (`0.6806` float, `0.6668` q8) because `Init_Win_bytes_forward` greedily traps shallow splits without `port`.
- At `t=2, d=3` (`0.402 s` mean), clear F1 is `0.718–0.720`, **but 2-tree TFHE noise (`mean ΔF1 = −0.0249`) drags simulation F1 down to `0.692–0.695`**, failing the `0.70` gate. Adding a 3rd or 4th tree (`0.55–0.67 s`) cuts `ΔF1` to `−0.0082` (`t=3`) and `−0.0028` (`t=4`), pushing all 8 `port`-equipped models over the gate!
- **8-bit feasibility confirmed by the complete 8-bit set 5 FHE run (`fhe_runs/20261203_181407_445332`, `0/25` PASS):** the earlier 256-model plaintext sweep (`plaintext_runs/20261204_000218_268889`) had already shown `0` depth-2 8-bit models reaching `F1 ≥ 0.70` (best: `core+window+port` at `0.6625`) and depth-3 8-bit models peaking at `0.7206` clear F1. The real FHE run now confirms that no 8-bit circuit clears the latency gate (see the 8-bit table below).

#### FHE Results — 8-Bit (`fhe_runs/20261203_181407_445332`, Set 5, 8-Bit CPU — 0/25 PASS)

All 25 circuits fail the `0.70 s` latency gate. The table shows the depth-2/3/4 shapes next to their 5-bit twins (all depth-5 circuits take `2.55–9.94 s`, `1.96–2.19×` slower than 5-bit except one outlier at `3.31×`):

| Feature Set | Shape | 8b Clear F1 | 8b Sim F1 | 8b ΔF1 | 8b Sim FPR | 8b Infer (s) | 5b Sim F1 | 5b Infer (s) | 5b Gate | Latency × |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `core+seg+win+port` | t=2, d=3 | 0.7206 | 0.6840 | −0.0366 | 17.24% | **0.7875** | 0.6953 | 0.4029 | FAIL *(F1)* | 1.95× |
| `core+seg+port` | t=2, d=3 | 0.7206 | 0.6744 | −0.0462 | 17.39% | 0.8324 | 0.6945 | 0.4015 | FAIL *(F1)* | 2.07× |
| `core+win+port` | t=3, d=3 | 0.7195 | 0.6968 | −0.0226 | 18.03% | 0.9840 | 0.7087 | 0.5533 | PASS | 1.78× |
| `core+seg+win+port` | t=3, d=3 | 0.7206 | 0.7058 | −0.0148 | 17.30% | 1.1385 | 0.7117 | 0.5523 | PASS | 2.06× |
| `core+seg+port` | t=3, d=3 | 0.7206 | 0.6985 | −0.0220 | 17.86% | 1.1574 | 0.7121 | 0.5498 | PASS | 2.11× |
| `core+port` | t=3, d=3 | 0.7187 | 0.6928 | −0.0259 | 18.41% | 1.1792 | 0.7093 | 0.5631 | PASS | 2.09× |
| `core+seg+win+port` | t=4, d=3 | 0.7206 | **0.7139** | −0.0067 | 17.60% | 1.3868 | 0.7173 | 0.6565 | PASS | 2.11× |
| `core+port` | t=4, d=3 | 0.7187 | 0.7065 | −0.0122 | 18.30% | 1.3998 | 0.7145 | 0.6626 | PASS | 2.11× |
| `core+seg+port` | t=2, d=4 | 0.8330 | 0.7528 | −0.0802 | 9.11% | 1.4923 | 0.7951 | 0.7229 | FAIL *(lat)* | 2.06× |
| `core+seg+win+port` | t=5, d=5 | 0.8739 | 0.8635 | −0.0104 | 6.65% | 9.9392 | 0.8821 | 3.0024 | FAIL *(lat)* | 3.31× |

**Key Observations:**
- **8-bit never passes on CIC-IDS-2017.** The fastest 8-bit circuit (`t=2, d=3`) takes `0.7875 s`, `12.5%` over the cap, and it also fails on simulation F1 (`0.684`). Every `t ≥ 3, d=3` circuit takes `0.98–1.41 s`, `1.8×–2.1×` slower than its 5-bit twin.
- **8-bit buys no accuracy at depth 3.** Clear F1 is the same to the third decimal (`0.7187–0.7206` vs. `0.7177–0.7196`), while simulation F1 falls by `0.003–0.023` because the larger TFHE circuit is noisier at `p_error = 0.01`. Per-shape 8-bit ΔF1 (simulation minus clear) is `−0.037` to `−0.049` for `t=2, d=3` and `−0.007` to `−0.012` for `t=4, d=3`.
- **The one real gain is clear F1 on a few non-passing shapes** (`core+segment` t=5, d=5: `0.8102` → `0.8821`; `core+segment` t=2, d=4: `0.7103` → `0.7491`). These are all depth ≥ 4, so they miss the latency gate regardless.
- **Recommendation for `CIC-IDS-2017`:** stay at 5 bits. The 5-bit `t=3–4, d=3` circuits stay the only passing family (`8/25`).

---

### 4.2 CSE-CIC-IDS-2018 (`cicids2018-kdd-models/`)

- **Dataset & Preprocessing:** `16,232,943` raw flows across 10 daily CICFlowMeter CSVs; `Infilteration` (`161,934` rows) excluded per project scope → `16,071,009` scoped rows (`83.9%` benign, `16.1%` attack across 13 families; `DDoS_HOIC`, `DDoS_LOIC_HTTP`, `DoS_Hulk` = `66.7%` of attacks) → cleaned & stratified-sampled to `2,000,000` rows (`1,200,000 / 400,000 / 400,000`).
- **Features:** Aligned 1-to-1 with `CIC-IDS-2017`: `core` (`Flow Byts/s`, `TotLen Bwd Pkts`, `Flow Pkts/s`, `Fwd IAT Min`, all `log1p`) + subsets of `Fwd Seg Size Min` (`segment`), `Init Fwd Win Byts` (`window`), and `Dst Port` (`port`, `log1p`).

#### Plaintext & Quantized Screen Winners (`screen_runs/20261128_135323_012712`)

| Feature Set | Winner Shape | Float Val F1 | Float Test F1 | Float FPR | q8 Test F1 | q7 Test F1 | q6 Test F1 | q5 Test F1 | Val-Rule Bits | Test `Bot` Recall (q8 / q5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core` | t=4, d=5 | **0.9183** | **0.9172** | **2.39%** | 0.9161 | 0.9065 | 0.8951 | 0.7456 | 8 | 0.956 / 0.978 |
| `core+segment` | t=2, d=5 | 0.9100 | 0.9115 | 3.52% | 0.9100 | 0.9009 | 0.8957 | 0.7530 | 8 | 0.956 / 0.978 |
| `core+window` | t=2, d=5 | 0.8060 | 0.8053 | 6.95% | 0.8797 | 0.8938 | 0.9030 | 0.7147 | 6 | 0.978 / 0.994 |
| `core+port` | t=2, d=5 | 0.8908 | 0.8923 | 4.45% | 0.8921 | 0.8847 | 0.8790 | 0.8847 | 8 | 0.983 / 0.983 |
| `core+segment+window` | t=2, d=5 | 0.8217 | 0.8220 | 6.67% | **0.9326** | **0.9220** | **0.9155** | 0.7249 | 8 | 0.930 / 0.941 |
| `core+segment+port` | t=2, d=5 | 0.8937 | 0.8953 | 4.44% | 0.8952 | 0.8885 | 0.8824 | **0.8894** | 8 | 0.983 / 0.983 |
| `core+window+port` | t=4, d=5 | 0.8008 | 0.8031 | 9.38% | 0.8906 | 0.8821 | 0.8751 | 0.8824 | 8 | 0.978 / 0.983 |
| `core+segment+window+port` | t=4, d=5 | 0.8008 | 0.8031 | 9.38% | 0.8909 | 0.8826 | 0.8754 | 0.8827 | 8 | 0.978 / 0.983 |

#### FHE Results (`20261128_140534`, `20261129_223029`, `20261130_155434` — 90 Unique Models: 4/65 PASS @ 5b, 0/25 PASS @ 8b; Plaintext `20261204_002319`: 256/256)

All **4 passing models** plus top unconstrained 5-bit and 8-bit models:

| Feature Set | Shape | Bits | Gate | Clear F1 | Sim F1 | ΔF1 | Sim FPR | Infer (s) | E2E (s) | Clear (ms) | Slowdown | Real Dis. | `Bot` | `Slowloris` | `LOIC_UDP` | `WebBF` | `XSS` | `SQLi` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core+port` | t=3, d=3 | 5 | **PASS** | 0.7403 | **0.7354** | −0.0049 | 11.31% | 0.6809 | 0.6858 | 0.265 | 2,569× | 4/100 | 0.512 | 0.193 | 0.000 | 0.467 | 1.000 | 1.000 |
| `core+seg+port` | t=3, d=3 | 5 | **PASS** | 0.7403 | 0.7348 | −0.0055 | 11.35% | 0.6823 | 0.6874 | 0.272 | 2,508× | 2/100 | 0.514 | 0.193 | 0.000 | 0.467 | 1.000 | 1.000 |
| `core+port` | t=2, d=3 | 5 | **PASS** | 0.7403 | 0.7152 | −0.0251 | 10.57% | **0.4842** | **0.4891** | 0.266 | 1,820× | 2/100 | 0.484 | 0.182 | 0.000 | 0.467 | 1.000 | 0.500 |
| `core+seg+port` | t=2, d=3 | 5 | **PASS** | 0.7403 | 0.7143 | −0.0260 | **10.55%** | 0.4846 | 0.4897 | 0.271 | **1,788×** | 6/100 | 0.478 | 0.167 | 0.000 | 0.400 | 1.000 | 1.000 |
| *`core+win+port` (5b peak)* | t=4, d=5 | 5 | FAIL *(lat)* | 0.8824 | **0.8753** | −0.0070 | 4.90% | 3.1380 | 3.1430 | 0.283 | 11,088× | 1/100 | 0.959 | 0.887 | 0.000 | 0.467 | 1.000 | 1.000 |
| *`core` (8b peak)* | t=4, d=5 | 8 | FAIL *(lat)* | **0.9161** | **0.8839** | −0.0321 | **3.24%** | 4.9017 | 4.9066 | 0.261 | 18,780× | 5/100 | 0.918 | 0.393 | 0.000 | 0.133 | 0.000 | 0.000 |
| *`core+seg+win` (q8 peak)* | t=2, d=5 | 8 | FAIL *(lat)* | **0.9326** | 0.8487 | **−0.0839** | 3.62% | 2.5038 | 2.5091 | 0.281 | 8,910× | 3/100 | 0.781 | 0.756 | 0.000 | 0.200 | 0.000 | 0.000 |

**Key Observations:**
- **Severe 5-bit cliff without `port`:** At depth 5, dropping from 6 bits to 5 bits loses **−0.15 to −0.19 F1** on `core` (`0.8951 → 0.7456`), `core+segment` (`0.8957 → 0.7530`), `core+window` (`0.9030 → 0.7147`), and `core+segment+window` (`0.9155 → 0.7249`), whereas adding `port` holds 5-bit test F1 flat at `0.882–0.889`.
- **Catastrophic 2-tree 8-bit TFHE noise:** Across the 25 paired shapes, 8-bit circuits suffer a median `−0.0538` Simulation−Clear F1 drop (worst: `core+port` t=2, d=5 drops **−0.1200**, from `0.8921` to `0.7722` with `5.48%` label disagreements!). Consequently, 5-bit `core+window+port` (`t=4, d=5`) achieves higher FHE simulation F1 (`0.8753` @ `3.14 s`) than its 8-bit counterpart (`0.8671` @ `5.08 s`).
- **Context vs. prior disjoint-block models (`STATUS.md`):** On the earlier strict disjoint 30-minute time-block split (`qualified_fhe_runs/20261031_170906_440932/`, CUDA), 5-bit linear Logistic Regression (`known_lr_c1`) achieved `0.9746` FHE sim F1, `0.80%` FPR, and `0.0156 s` end-to-end latency on known families (dominated by `78.7%` LOIC-HTTP), whereas custom encrypted unknown-anomaly circuits (`standard_benign_distance`, `pca_reconstruction_32`) failed the FHE gate. The new Random Forest pipeline evaluates all 13 scoped families uniformly on CPU, clearing the 0.70 s gate at `0.48–0.68 s` without GPU acceleration, though still on an optimistic row split.

---

### 4.3 CIC-UNSW-NB15 (`cicunswnb15-models/`)

- **Dataset & Preprocessing:** `447,915` flows (`358,332` benign `80.0%`, `89,583` attack `20.0%` across 9 families; `Exploits` + `Fuzzers` = `67.6%` of attacks), stratified `60/20/20` row split (`268,749 / 89,583 / 89,583`). No capture/timestamp ID exists in the raw bundle.
- **Features:** `core` = `Bwd Packets/s` (`log1p`), `Down/Up Ratio` (clip at 6), `Fwd IAT Mean` (`log1p`), `FIN Flag Count` (`identity`); add-ons = `Fwd Packet Length Mean` (`length`, `log1p`), `Fwd Seg Size Min` (`segment`, `identity`), `Bwd Init Win Bytes` (`window`, `identity`).
- **Complete 100% Grid Coverage:** `CIC-UNSW-NB15` is the **only dataset with complete FHE compilation across all 72 forest shapes (`t ∈ {3,4,5}`, `d ∈ {3,4,5}`, 8 feature sets) at BOTH 5 bits (72/72) and 8 bits (72/72)**, plus 3 validation-selected 7-bit winners and all 144 plaintext timing benchmarks.

![CIC-UNSW-NB15 Complete 72-Shape 5-Bit vs 8-Bit Matrix](assets/08_cicunswnb15_complete_grid.png)

#### Plaintext & Quantized Screen Winners (`screen_runs/20261120_125444_465319`)

| Feature Set | Winner Shape | Float Val F1 | Float Test F1 | Float FPR | q8 Test F1 | q7 Test F1 | q6 Test F1 | q5 Test F1 | Val-Rule Bits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `core` | t=4, d=5 | 0.9073 | 0.9052 | 4.98% | 0.9053 | 0.9045 | 0.8966 | 0.8952 | 8 |
| `core+length` | t=3, d=5 | 0.9318 | 0.9310 | 3.60% | 0.9312 | 0.9276 | 0.9191 | 0.9207 | 8 |
| `core+segment` | t=4, d=5 | **0.9484** | **0.9484** | **2.65%** | **0.9484** | **0.9484** | **0.9484** | **0.9484** | 7 |
| `core+window` | t=5, d=5 | 0.9456 | 0.9453 | 2.77% | 0.9455 | 0.9457 | 0.9455 | 0.9397 | 8 |
| `core+length+segment` | t=3, d=5 | 0.9473 | 0.9472 | 2.72% | 0.9472 | 0.9472 | 0.9472 | 0.9472 | 5 |
| `core+length+window` | t=4, d=5 | 0.9469 | 0.9467 | 2.75% | 0.9468 | 0.9467 | 0.9467 | 0.9451 | 8 |
| `core+segment+window` | t=5, d=5 | 0.9472 | 0.9481 | 2.67% | 0.9481 | 0.9481 | 0.9480 | 0.9479 | 7 |
| `core+length+segment+window` | t=3, d=5 | 0.9471 | 0.9481 | 2.67% | 0.9481 | 0.9480 | 0.9480 | 0.9478 | 7 |

#### All 15 Passing FHE Models (All 5-Bit, Depth 3 — 15/72 @ 5b, 0/72 @ 8b)

| Feature Set | Shape | Clear F1 | Sim F1 | ΔF1 | Sim FPR | Infer (s) | E2E (s) | Clear (ms) | Slowdown | Real Dis. | Min Rare-Family Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `core+len+seg+win` | t=4, d=3 | 0.9274 | **0.9248** | −0.0026 | **3.90%** | 0.6054 | 0.6106 | 0.277 | 2,185× | 2/100 | 0.987 (`Analysis`) |
| `core+len+seg` | t=4, d=3 | 0.9254 | 0.9240 | −0.0014 | 4.03% | 0.6965 | 0.7019 | 0.271 | 2,570× | 4/100 | 0.978 (`Backdoor`) |
| `core+seg+win` | t=4, d=3 | 0.9274 | 0.9238 | −0.0036 | **3.90%** | 0.5971 | 0.6022 | 0.274 | 2,179× | 1/100 | 0.987 (`Analysis`) |
| `core+len+seg+win` | t=3, d=3 | 0.9274 | 0.9228 | −0.0046 | 3.97% | 0.5151 | 0.5202 | 0.277 | **1,859×** | 4/100 | 0.980 (`Worms`) |
| `core+seg+win` | t=3, d=3 | 0.9274 | 0.9221 | −0.0053 | 3.97% | **0.5088** | **0.5138** | 0.272 | 1,871× | 0/100 | 0.978 (`Backdoor`) |
| `core+len+seg` | t=3, d=3 | 0.9254 | 0.9216 | −0.0038 | 4.10% | 0.5966 | 0.6020 | 0.276 | 2,162× | 0/100 | 0.980 (`Worms`) |
| `core+seg` | t=3, d=3 | 0.9254 | 0.9209 | −0.0045 | 4.11% | 0.6088 | 0.6140 | 0.267 | 2,280× | 0/100 | 0.974 (`Analysis`) |
| `core+len+win` | t=4, d=3 | 0.9117 | 0.9085 | −0.0032 | 4.54% | 0.6164 | 0.6215 | 0.271 | 2,274× | 4/100 | 0.944 (`Backdoor`) |
| `core+win` | t=4, d=3 | 0.9117 | 0.9082 | −0.0035 | 4.55% | 0.5988 | 0.6037 | 0.317 | 1,889× | 6/100 | 0.944 (`Backdoor`) |
| `core+len+win` | t=3, d=3 | 0.9117 | 0.9066 | −0.0050 | 4.60% | 0.5360 | 0.5413 | 0.281 | 1,908× | 6/100 | 0.964 (`Recon`) |
| `core+win` | t=3, d=3 | 0.9117 | 0.9064 | −0.0053 | 4.61% | 0.5169 | 0.5218 | 0.265 | 1,951× | 2/100 | 0.956 (`Backdoor`) |
| **`core` (pure behavioral)** | t=4, d=3 | 0.8904 | **0.8887** | −0.0017 | 5.83% | 0.6052 | 0.6099 | 0.263 | 2,301× | 3/100 | 0.956 (`Backdoor`) |
| `core+len` | t=4, d=3 | 0.8904 | 0.8885 | −0.0019 | 5.87% | 0.6073 | 0.6122 | 0.269 | 2,258× | 3/100 | 0.956 (`Backdoor`) |
| `core+len` | t=3, d=3 | 0.8904 | 0.8874 | −0.0030 | 5.91% | 0.5108 | 0.5157 | 0.270 | 1,892× | 2/100 | 0.956 (`Backdoor`) |
| **`core` (pure behavioral)** | t=3, d=3 | 0.8904 | **0.8867** | −0.0037 | 5.93% | 0.5225 | 0.5272 | 0.261 | 2,002× | 0/100 | 0.956 (`Backdoor`) |

*(Note: `core+segment` t=4, d=3, 5b missed the 0.70 s cutoff by just **1.8 ms** at `0.7018 s` with sim F1 `0.9236`.)*

**Key Observations:**
- **Pure behavioral `core` is remarkably strong:** Even after stripping out capture-constant `segment` (`Fwd Seg Size Min == 32` is 81.4% of benign and 0% of attacks) and `window` (`Bwd Init Win Bytes == 16384` across attacks), `core` alone clears the FHE gate at `0.5225 s` (`F1 = 0.8867`, `0/100` real-FHE label disagreements) and `0.6052 s` (`F1 = 0.8887`) with `≥ 95.6%` recall on every rare attack family.
- **Complete 5-bit dominance over 8-bit:** Across all 72 paired shapes, 8-bit takes `1.63×–2.18×` longer (minimum 8-bit latency is `0.857 s` vs. `0.509 s` at 5-bit) while delivering **lower FHE simulation F1** (`median −0.0038`, worst `−0.0178`).

---

### 4.4 NSL-KDD (`kdd99-models/`)

- **Dataset & Preprocessing:** Official NSL-KDD split (`Train.txt` = `125,973` rows split `75/25` stratified into `94,479` train / `31,494` validation; `Test.txt` = `22,544` rows held strictly untouched as test). `difficulty_level` dropped to prevent benchmark-metadata leakage. `Test.txt` introduces **17 novel attack subtypes** (`16.6%` of test rows) unseen in `Train.txt` and shifts `R2L` from `1.70%` to `22.48%` of attacks.
- **Features:** `core` = `src_bytes` (`log1p`), `dst_bytes` (`log1p`), `count` (`log1p`), `same_srv_rate` (`identity`); add-ons = `dst_host_srv_count` (`host`), `dst_host_same_src_port_rate` (`srcport`), `logged_in` (`login`) — all `identity`.

#### Plaintext & Quantized Screen Winners (`screen_runs/20261201_135420_178641`)

| Feature Set | Winner Shape | Float Val F1 | Float Test F1 | Val→Test Gap | Float Test FPR | q8 Test F1 | q7 Test F1 | q6 Test F1 | q5 Test F1 | Val-Rule Bits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core` | t=3, d=5 | 0.9618 | 0.7242 | −0.2376 | **2.32%** | 0.7239 | 0.7245 | 0.7240 | 0.7421 | 5 |
| `core+host` | t=4, d=5 | 0.9687 | 0.7704 | −0.1983 | 2.90% | 0.7625 | 0.7454 | 0.7626 | **0.8078** | 7 |
| `core+srcport` | t=3, d=5 | 0.9695 | 0.7601 | −0.2094 | 2.72% | 0.7683 | 0.7482 | 0.7684 | 0.7813 | 6 |
| `core+login` | t=3, d=5 | 0.9650 | 0.7240 | −0.2410 | 2.33% | 0.7237 | 0.7226 | 0.7238 | 0.7467 | 8 |
| `core+host+srcport` | t=5, d=5 | 0.9686 | 0.7645 | −0.2041 | 3.23% | **0.7810** | 0.7291 | 0.7537 | 0.7762 | 7 |
| `core+host+login` | t=4, d=5 | **0.9719** | 0.7703 | −0.2016 | 2.90% | 0.7723 | 0.7454 | 0.7624 | 0.7849 | 7 |
| `core+srcport+login` | t=3, d=5 | 0.9696 | 0.7599 | −0.2097 | 2.76% | 0.7681 | 0.7481 | 0.7682 | 0.7816 | 6 |
| `core+host+srcport+login` | t=2, d=5 | 0.9716 | **0.7707** | −0.2009 | 3.25% | **0.7810** | 0.7400 | 0.7625 | 0.7661 | 7 |

#### Curated Top & Representative Passing FHE Models (`20261201_135510` @ 5b: **46/72 PASS**; `20261201_234537` @ 8b: **21/72 PASS**)

| Operating Point / Role | Feature Set | Shape | Bits | Clear F1 | Sim F1 | ΔF1 | Sim FPR | Infer (s) | E2E (s) | Clear (ms) | Slowdown | `DoS` | `Probe` | `R2L` | `U2R` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best Overall PASS (8b)** | `core+srcp+login` | t=4, d=2 | 8 | 0.7978 | **0.7951** | −0.0027 | 9.11% | 0.6922 | 0.6975 | 0.388 | 1,784× | 0.793 | **0.987** | **0.257** | 0.075 |
| **Best Core PASS (8b)** | `core` | t=3, d=2 | 8 | 0.7978 | 0.7862 | −0.0116 | 9.09% | 0.6209 | 0.6258 | 0.262 | 2,370× | 0.789 | 0.955 | 0.237 | 0.075 |
| **Fast 8b PASS** | `core` | t=2, d=2 | 8 | 0.7978 | 0.7838 | −0.0140 | 10.78% | 0.4449 | 0.4497 | 0.261 | 1,705× | 0.791 | 0.964 | 0.245 | 0.075 |
| **Best Low-FPR PASS (5b)** | `core+host+login` | t=3, d=3 | 5 | 0.7894 | **0.7839** | −0.0055 | **3.72%** | 0.6799 | 0.6849 | 0.276 | 2,463× | **0.841** | 0.862 | 0.049 | 0.090 |
| **Fast Low-FPR d=3 (5b)** | `core+host` | t=2, d=3 | 5 | 0.7893 | 0.7785 | −0.0107 | 4.05% | 0.5136 | 0.5188 | 0.270 | 1,902× | 0.826 | 0.862 | 0.061 | 0.060 |
| **Best Ultra-Fast Core (5b)** | `core` | t=2, d=2 | 5 | 0.7475 | 0.7488 | +0.0013 | 3.73% | 0.3028 | 0.3077 | 0.266 | 1,138× | 0.751 | 0.884 | 0.051 | 0.075 |
| **Fastest PASS Overall** | `core+host+login` | t=2, d=2 | 5 | 0.7193 | 0.7174 | −0.0019 | **3.35%** | **0.2769** | **0.2819** | 0.274 | **1,010×** | 0.684 | 0.876 | 0.045 | 0.075 |
| *Peak Unconstrained (5b)* | *`core+host`* | *t=4, d=5* | *5* | *0.8078* | *0.7978* | *−0.0101* | *3.23%* | *3.0657* | *3.0715* | *0.382* | *8,026×* | *0.845* | *0.896* | *0.086* | *0.060* |

**Passing breakdown by shape:**
- **5-bit (46/72 PASS):** `t=2,d=2` (8/8, `0.294 s`), `t=3,d=2` (8/8, `0.387 s`), `t=4,d=2` (8/8, `0.426 s`), `t=5,d=2` (8/8, `0.513 s`), `t=2,d=3` (8/8, `0.492 s`), and `t=3,d=3` (6/8, `0.688 s` — 2 shapes barely exceeded `0.70 s` at `0.701 s`). All `t=4,d=3` (`0.825 s`) and `d ≥ 4` (`≥ 0.878 s`) exceed the latency cap.
- **8-bit (21/72 PASS):** `t=2,d=2` (8/8, `0.465 s`), `t=3,d=2` (8/8, `0.630 s`), and `t=4,d=2` (5/8, `0.677–0.696 s`). All `t=5,d=2` (`0.853 s`) and `d ≥ 3` (`≥ 0.783 s`) exceed the latency cap.

**Key Observations:**
- **Choosing between 5-bit `d=3` and 8-bit `d=2`:** This is the cleanest operational trade-off in the repository. For low-alert-fatigue monitoring, **5-bit `core+host+login` (`t=3, d=3`, `0.6799 s`)** delivers `F1 = 0.7839` at **`3.72%` FPR** (`precision = 0.9593`). If maximizing unseen `R2L` and `Probe` sensitivity matters more than alert volume, **8-bit `core+srcport+login` (`t=4, d=2`, `0.6922 s`)** delivers **`F1 = 0.7951`**, `Probe = 0.987`, and **5× higher `R2L` recall (`0.257` vs. `0.049`)**, at `9.11%` FPR.
- **Zero-overfitting benefit of shallow FHE trees:** Because `Test.txt` contains 17 unseen attack subtypes, depth-2 and depth-3 trees (`0.784–0.795` FHE sim F1) practically match depth-5 (`0.798`) while running **4.4×–6.8× faster** — showing that FHE's structural preference for shallow trees aligns naturally with out-of-distribution generalization.

---

## 5. Recommendations & Next Steps

### Engineering & Modeling Recommendations

1. **Standardize on `5-bit` quantization and `trees ∈ {3, 4}` for CPU FHE Random Forests.** Avoid `t = 2` whenever latency permits (`t = 3` or `t = 4` suppresses TFHE simulation error by 4×–15× under `p_error = 0.01`). Avoid `8-bit` for `depth ≥ 3` on CPU: it costs `1.6×–2.1×` latency and frequently degrades encrypted simulation F1 via amplified PBS noise.
2. **Add an operational benign-FPR ceiling (e.g., `≤ 5%` or `≤ 10%`) alongside the `F1 ≥ 0.70` gate.** Passing `CIC-IDS-2017` models (`17.6%–18.1%` FPR) satisfy the current gate mathematically but would generate excessive false alarms in a 5G/O-RAN Near-RT RIC or xApp deployment.
3. **Always report pure behavioral `core` beside fingerprint-assisted sets (`port`, `segment`, `window`).** On `CIC-IDS-2017` and `CSE-CIC-IDS-2018`, shallow FHE passing depends entirely on `Destination Port`; on `CIC-UNSW-NB15`, `Fwd Seg Size Min == 32` is a dataset-specific capture constant. Keeping `core` tracked explicitly preserves scientific honesty.
4. **Decouple Concrete ML calibration set size from training set size.** Compile time is strictly linear at `~0.63 ms / training row` (`~12.6 min` per circuit on 1.2M rows). Passing a stratified `10k–50k`-row calibration sample to `model.compile(...)` (after fitting on all 1.2M rows) would shrink compilation from `~12.6 min` to `< 30 s` per circuit with negligible bound drift.

### Remaining Experiment Runs on the Dataset Machine

All four datasets now have **complete screen, 5-bit FHE, 8-bit set 5 FHE, and 100% plaintext timing coverage** (`912/912` clear models); `CIC-IDS-2017` 8-bit set 5 was committed on 2026-12-05 (`0ccf494`) with `0/25` passing. Matched set 5 coverage is now `25` shapes at both 5 and 8 bits for `CIC-IDS-2017` and `CSE-CIC-IDS-2018`. `CSE-CIC-IDS-2018` also keeps `40` extra 5-bit shapes from the interrupted set 4 run; treat them as exploratory when comparing bit widths. One follow-up remains:

1. **Evaluate session-disjoint / capture-day generalization** for the passing `CIC-IDS-2017` and `CSE-CIC-IDS-2018` shallow Random Forests (mirroring the `NSL-KDD` holdout and legacy 30-minute block discipline in `STATUS.md`) before making deployment claims beyond optimistic row-split screening.

---

## Appendix: Visualizations Index (`assets/`)

| File | Description |
|---|---|
| [`assets/01_cross_dataset_pareto.png`](assets/01_cross_dataset_pareto.png) | 2×2 FHE simulation attack F1 vs. real CPU inference latency Pareto frontiers & deployment gate across all 4 datasets (5-bit vs. 8-bit) |
| [`assets/02_latency_scaling_and_overhead.png`](assets/02_latency_scaling_and_overhead.png) | FHE inference latency scaling vs. forest leaf capacity (`trees × 2^depth`) and log-scale execution phase breakdown vs. plaintext clear inference (all 912 models) |
| [`assets/03_fhe_noise_and_bitwidth.png`](assets/03_fhe_noise_and_bitwidth.png) | TFHE approximation noise (`p_error = 0.01`) vs. ensemble tree count (2-tree fragility) and paired 8-bit vs. 5-bit F1 gain vs. latency multiplier |
| [`assets/04_feature_set_and_quantization.png`](assets/04_feature_set_and_quantization.png) | 2×2 feature-set ablation and Float vs. 8-bit vs. 5-bit quantization comparison for validation-winning shapes |
| [`assets/05_grid_heatmaps_plaintext.png`](assets/05_grid_heatmaps_plaintext.png) | 4×2 full plaintext screen validation F1 heatmaps (`trees × depth`) comparing behavioral `core` vs. top feature set, with FHE passing shapes outlined |
| [`assets/06_family_recall_profiles.png`](assets/06_family_recall_profiles.png) | 2×2 per-attack-family FHE simulation recall profiles contrasting passing, core, and peak unconstrained models |
| [`assets/07_nslkdd_generalization_and_fpr.png`](assets/07_nslkdd_generalization_and_fpr.png) | Optimistic row splits vs. NSL-KDD unseen-attack holdout (`Val F1` vs. `Test F1`) and operational benign FPR vs. FHE F1 across all 94 passing models |
| [`assets/08_cicunswnb15_complete_grid.png`](assets/08_cicunswnb15_complete_grid.png) | Complete 72-shape 5-bit vs. 8-bit FHE sweep heatmap on `CIC-UNSW-NB15` (simulation F1, real latency, and gate pass boundary) |
| [`assets/09_plaintext_vs_fhe_slowdown.png`](assets/09_plaintext_vs_fhe_slowdown.png) | Encrypted-over-plaintext inference slowdown vs. forest leaf capacity and per-dataset slowdown distributions across all 4 datasets (`912` timed clear models, `403` matched FHE circuits) |

> **Figure freshness:** Charts `01`, `02`, `03`, and `09` (and the "`403` matched FHE circuits" in the last row) were generated before the `CIC-IDS-2017` 8-bit set 5 run and still show `406` compiled circuits and `169` 8-bit models. The tables and text above use the updated `431` / `194` / `428`-matched counts. Regenerate those four charts to match.
