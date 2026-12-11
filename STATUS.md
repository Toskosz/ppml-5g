# PPML-5G experiment status

Updated: 2026-12-06

## CIC-IDS-2017 feature-set screen, FHE compile, and plaintext timing

`cicids2017-models/` applies the standardized three-script Random Forest
methodology from `cicids2018-kdd-models/`, `cicunswnb15-models/`, and
`kdd99-models/` (`screen_feature_sets.py`, `compile_screen_fhe.py`,
`time_plaintext_models.py`, sharing `cicids2018-kdd-models/gpu_utils.py`):
every tree count in `2, 3, 4, 5` × every depth in `2, 3, 4, 5` across `8`
feature sets (`128` forest shapes total; `256` quantized clear models across
`5` and `8` bits).

Feature sets and protocol (`cicids2017-models/FEATURES.md`):

- **Scope and sample:** Streams all `*.csv` files under `CIC-IDS-2017/`
  (accepting `MachineLearningCVE` or `TrafficLabelling` exports) in
  `200,000`-row chunks with `latin1` encoding, strips whitespace from headers,
  normalizes `Web Attack` dash/encoding variants, drops blank rows, `NaN`/`±inf`,
  and negative CICFlowMeter overflow artifacts (including
  `min_seg_size_forward < 0`), then stratified-samples `2,000,000` rows at
  `seed = 0` (`--sample-rows 2000000`, `<= 0` refused) before a `60/20/20`
  (`1,200,000 / 400,000 / 400,000`) row split stratified across all `15`
  canonical codes (`Benign` + `14` attack families).
- **Core (`4` behavioral columns, all `log1p`):** `Flow Bytes/s`,
  `Total Length of Bwd Packets`, `Flow Packets/s`, `Fwd IAT Min`.
- **Add-ons (`3` header/stack/port columns, all `7` non-empty subsets):**
  `min_seg_size_forward` (`segment`, unchanged), `Init_Win_bytes_forward`
  (`window`, unchanged), `Destination Port` (`port`, `log1p`).

Commands to run on the dataset machine from `cicids2017-models/`:

```bash
cd cicids2017-models
python screen_feature_sets.py
python compile_screen_fhe.py --device auto
python compile_screen_fhe.py --set 2 --bits 5 --device cpu
python compile_screen_fhe.py --set 5 --bits 5 --device cpu
python compile_screen_fhe.py --set 5 --bits 8 --device cpu
python time_plaintext_models.py
```

### Cross-dataset max_features ablation (complete, `--grid feasible`)

`max_features_ablation.py` in each of the four model directories
(`cicids2017-models/`, `cicids2018-kdd-models/`, `cicunswnb15-models/`, and
`kdd99-models/`, sharing `max_features_ablation_common.py`) compares
`max_features` in `{1.0, sqrt}` at 5 bits in clear mode (`fhe="disable"`) over
forest seeds `0 1 2`. Same data, split, scaling, and `class_weight="balanced"`
as each directory's `screen_feature_sets.py`; the circuit shape `(t, d, b)`
and `p_error = 0.01` do not change, so no FHE compile is needed.

Completed `--grid feasible` runs (208 shapes × 2 settings × 3 seeds = 1,248
fits total):

| Dataset | Run Directory | Feasible (`sqrt − 1.0`) | Passing 5b (`sqrt − 1.0`) | Mean Seed SD (`1.0` vs `sqrt`) |
|---|---|---:|---:|---|
| **CIC-IDS-2017** | `cicids2017-models/max_features_runs/20261210_213931_050305/report.txt` | `−0.0123` (24/64) | `−0.0075` (3/8) | `0.0000` vs `0.0450` |
| **CSE-CIC-IDS-2018** | `cicids2018-kdd-models/max_features_runs/20261210_215319_507650/report.txt` | `+0.0268` (48/64) | `−0.0157` (1/4) | `0.0047` vs `0.0437` |
| **CIC-UNSW-NB15** | `cicunswnb15-models/max_features_runs/20261210_221941_354998/report.txt` | `−0.0086` (9/16) | `−0.0101` (8/15) | `0.0003` vs `0.0206` |
| **NSL-KDD** | `kdd99-models/max_features_runs/20261210_220924_765231/report.txt` | `+0.0069` test / `−0.0056` val | `+0.0087` test / `−0.0011` val | `0.0041` vs `0.0260` |

```bash
cd cicids2017-models && python max_features_ablation.py --grid feasible
cd cicids2018-kdd-models && python max_features_ablation.py --grid feasible
cd cicunswnb15-models && python max_features_ablation.py --grid feasible
cd kdd99-models && python max_features_ablation.py --grid feasible
```

### CIC-IDS-2017 class-weight and threshold ablation (pending)

`cicids2017-models/class_weight_ablation.py` answers the reviewer question of
whether `class_weight="balanced"` causes the 17.6%-18.1% benign FPR of the
passing depth-3 circuits. Every screen and FHE run so far used `"balanced"`.
The script refits the quantized forests with other weightings (`balanced`,
`none`, `attack:<w>` = `{0: 1, 1: w}`), scores each at the deployed argmax rule
and at a validation-chosen decision threshold (highest validation F1 with
validation benign FPR <= 5%), and flags models with validation F1 >= 0.70 and
FPR <= 5%. Same data, split, scaling, seed, and forest settings as
`screen_feature_sets.py`. The circuit shape (trees, depth, bits) does not
change. Nothing here has been run yet.

```bash
cd cicids2017-models
python class_weight_ablation.py --grid passing            # 8 paper circuits x 6 weightings (fast, clear mode)
python class_weight_ablation.py                           # 8 sets x 8 feasible shapes x 6 weightings, 5 bits
python class_weight_ablation.py --fhe-top 1 --fhe-records 100 --device cpu   # also compile, simulate, and time the best eligible circuits
python class_weight_ablation.py --resume class_weight_runs/<timestamp>        # continue a stopped run
python class_weight_ablation.py --resume class_weight_runs/<timestamp> --report-only
```

Output: `class_weight_runs/<timestamp>/` with `ablation.csv`, `report.txt`,
`ablation_table.tex`, and `fhe_candidates.csv` when `--fhe-top` is set. The
FHE stage compiles each circuit (about 12 minutes each on CPU). Threshold rows
use `predict_proba`; the real-FHE timing only measures the circuit, since the
threshold is applied after decryption.

`compile_screen_fhe.py` auto-discovers the latest completed
`screen_runs/<timestamp>/report.txt` when `--source` is omitted and supports
the same `--set 1..5` tiers and pass rule as `cicids2018-kdd-models/`:

- For `--set 1`, refit clear validation and test attack F1 and benign FPR are
  within `0.001` of the screen report.
- Clear test attack F1 and FHE simulation attack F1 are `>= 0.70`.
- Mean FHE inference latency (`server.run` alone, encrypt and decrypt recorded
  beside it) across `100` shared stratified test records is `<= 0.70` seconds.

### CIC-IDS-2017 completed runs

| Stage | Run | Scope | Result |
|---|---|---|---|
| Screen | `screen_runs/20261202_161629_643711/` | 128 shapes + 32 quantized fits | done |
| FHE | `fhe_runs/20261202_162747_641889/` | Set 5, 5 bits, CPU, 25 circuits | 8 of 25 pass |
| FHE | `fhe_runs/20261203_181407_445332/` | Set 5, 8 bits, CPU, 25 circuits | 0 of 25 pass |
| Plaintext | `plaintext_runs/20261204_000218_268889/` | 128 shapes x {5, 8} bits | 256 of 256 |

The 8-bit run (committed in `0ccf494`, whose message says `cicids2018` by
mistake) uses the same 25 shapes as the 5-bit run. Every circuit fails the
0.70-second gate. The fastest is `core+segment+window+port`, 2 trees, depth 3,
at 0.788 s, and it also misses simulation F1 (0.684). The depth-3 circuits
with 3 or 4 trees take 0.98 to 1.41 seconds (1.8 to 2.1 times their 5-bit
twins). Clear F1 stays at 0.7187 to 0.7206, and simulation F1 drops 0.003 to
0.023 against 5 bits. Depth-5 circuits take 2.55 to 9.94 seconds. 5 bits stays
the only passing width for this dataset. No more CIC-IDS-2017 runs are pending;
the 5-bit and 8-bit set 5 runs are now matched at 25 shapes each.

Across all four datasets there are now 431 compiled circuits: 234 at 5 bits,
194 at 8 bits, and 3 at 7 bits (CIC-UNSW-NB15 set 1). 94 pass (73 at 5 bits,
21 at 8 bits, all 21 on NSL-KDD). CSE-CIC-IDS-2018 keeps 40 extra 5-bit shapes
from the interrupted set 4 run, so only set 5 is matched across bit widths
there. `REPORT.md` charts 01, 02, 03, and 09 predate this run and need
regenerating.

## NSL-KDD (KDD99) feature-set screen, FHE compile, and plaintext timing

`kdd99-models/` brings back the repository's original NSL-KDD split from `main`
(`Train.txt` and `Test.txt` at the repo root) and applies the standardized
three-script Random Forest methodology from `cicids2018-kdd-models/` and
`cicunswnb15-models/` (`screen_feature_sets.py`, `compile_screen_fhe.py`,
`time_plaintext_models.py`, sharing `cicids2018-kdd-models/gpu_utils.py`):
every tree count in `2, 3, 4, 5` × every depth in `2, 3, 4, 5` across `8`
feature sets (`128` forest shapes total; `256` quantized clear models across
`5` and `8` bits).

Feature sets and protocol (`kdd99-models/FEATURES.md`):

- **Split and scope:** Uses the official NSL-KDD split (`../Train.txt`,
  `125,973` rows; `../Test.txt`, `22,544` rows). `difficulty_level` is dropped
  to prevent benchmark-metadata leakage. `Train.txt` is split `75/25`
  (`94,479 / 31,494`) stratified on the `5` canonical family codes (`Benign`,
  `DoS`, `Probe`, `R2L`, `U2R`) at `seed = 0`, while `Test.txt` is held strictly
  untouched as `test` (including its `17` novel attack subtypes unseen in
  `Train.txt`).
- **Core (`4` behavioral columns):** `src_bytes` (`log1p`), `dst_bytes`
  (`log1p`), `count` (`log1p`), `same_srv_rate` (`identity`).
- **Add-ons (`3` host-history / session-state columns, all `7` non-empty
  subsets):** `dst_host_srv_count` (`host`, `identity`),
  `dst_host_same_src_port_rate` (`srcport`, `identity`), `logged_in` (`login`,
  `identity`).

Commands to run on the dataset machine from `kdd99-models/`:

```bash
cd kdd99-models
python screen_feature_sets.py
python compile_screen_fhe.py --device auto
python compile_screen_fhe.py --set 2 --bits 5 --device cpu
python compile_screen_fhe.py --set 5 --bits 5 --device cpu
python compile_screen_fhe.py --set 5 --bits 8 --device cpu
python time_plaintext_models.py
```

`compile_screen_fhe.py` auto-discovers the latest completed
`screen_runs/<timestamp>/report.txt` when `--source` is omitted and supports
the same `--set 1..5` tiers and pass rule as `cicids2018-kdd-models/`:

- For `--set 1`, refit clear validation and test attack F1 and benign FPR are
  within `0.001` of the screen report.
- Clear test attack F1 and FHE simulation attack F1 are `>= 0.70`.
- Mean FHE inference latency (`server.run` alone, encrypt and decrypt recorded
  beside it) across `100` shared stratified test records is `<= 0.70` seconds.

## CSE-CIC-IDS-2018 feature-set screen, FHE compile, and plaintext timing (refactored)

`cicids2018-kdd-models/` now mirrors the three-script architecture of
`cicunswnb15-models/` (`screen_feature_sets.py`, `compile_screen_fhe.py`,
`time_plaintext_models.py`) and widens the forest grid to include `2` trees and
depth `2`: every tree count in `2, 3, 4, 5` × every depth in `2, 3, 4, 5`
across `8` feature sets (`128` forest shapes total; `256` quantized clear models
across `5` and `8` bits). Earlier SVD, anomaly, and logistic-regression scripts
are archived in `cicids2018-kdd-models/legacy/`, with all completed run folders
left in place.

Feature sets and protocol (`cicids2018-kdd-models/FEATURES.md`):

- **Scope and sample:** `Infilteration` is excluded per project scope. The ten
  CSVs in `CIC-IDS-2018/` are streamed in `200,000`-row chunks (`9` columns
  only), cleaned (`NaN`/`±inf`, repeated headers, negative durations/IATs, and
  invalid ports removed), and stratified-sampled to `2,000,000` rows at
  `seed = 0` (`--sample-rows 2000000`; `<= 0` is refused under the `20 GiB` RAM
  cap), then split `60/20/20` (`1,200,000 / 400,000 / 400,000`) stratified on
  the `14` scoped label codes. As in `cicunswnb15-models`, this row split is an
  optimistic screen across all `13` scoped attack families.
- **Core (`4` behavioral columns, all `log1p`):** `Flow Byts/s`,
  `TotLen Bwd Pkts`, `Flow Pkts/s`, `Fwd IAT Min`.
- **Add-ons (`3` header/stack/port columns, all `7` non-empty subsets):**
  `Fwd Seg Size Min` (`segment`, unchanged), `Init Fwd Win Byts` (`window`,
  unchanged), `Dst Port` (`port`, `log1p`).

Commands to run on the dataset machine from `cicids2018-kdd-models/`:

```bash
cd cicids2018-kdd-models
python screen_feature_sets.py
python compile_screen_fhe.py --device auto
python compile_screen_fhe.py --set 2 --bits 5 --device cpu
python compile_screen_fhe.py --set 4 --bits 5 --device cpu
python compile_screen_fhe.py --set 5 --bits 5 --device cpu
python time_plaintext_models.py
```

`compile_screen_fhe.py` auto-discovers the latest completed
`screen_runs/<timestamp>/report.txt` when `--source` is omitted:

- `--set 1` (default): the `8` plaintext validation winners, refit at
  `8, 7, 6, 5` bits (`--bits` overrides the validation bit-width rule).
- `--set 2`: the best shallow forest (`depth <= 3`) per feature set from
  `plaintext.csv` beside the source report (requires `--bits`).
- `--set 3`: every remaining forest in the `128`-model grid not in sets 1 or 2
  (requires `--bits`).
- `--set 4`: all `128` forests in the `2..5 × 2..5` grid (requires `--bits`).
- `--set 5`: the `8` plaintext validation winners plus latency-feasible
  candidates from `plaintext.csv` (`attack_f1 >= 0.70` and
  `trees * 2**depth <= 32` leaves, deduplicated; requires `--bits`).

Pass rule (matches `cicunswnb15-models/compile_screen_fhe.py`):

- For `--set 1`, refit clear validation and test attack F1 and benign FPR are
  within `0.001` of the screen report.
- Clear test attack F1 and FHE simulation attack F1 are `>= 0.70`.
- Mean FHE inference latency (`server.run` alone, encrypt and decrypt recorded
  beside it) across `100` shared stratified test records is `<= 0.70` seconds.

### CSE-CIC-IDS-2018 class-weight and threshold ablation (pending)

`cicids2018-kdd-models/class_weight_ablation.py` runs all needed CSE-CIC-IDS-2018
class-weight, threshold, and FHE confirmation experiments in one command:

```bash
cd cicids2018-kdd-models
python class_weight_ablation.py
```

By default this sweeps all `9` weightings (`balanced`, `none`, `attack:0.5`,
`attack:0.25`, `attack:1.25`, `attack:1.5`, `attack:1.75`, `attack:2`,
`attack:3`) across all `8` feature sets and all CPU-viable shapes (`depth=2`
with `trees` `2..5` and `depth=3` with `trees` `2..3` at `5` bits; `48` shapes,
`432` fits), evaluates both `argmax` and validation-chosen thresholds, and
automatically compiles, TFHE-simulates (`50,000` stratified test rows), and
times `100` real CPU FHE records for the top eligible (`F1 >= 0.70`, `FPR <= 5%`)
circuit per distinct weighting (skipping exact clear argmax duplicates).
Pass `--grid passing` to restrict to the `4` paper passing circuits
(`core+port`, `core+segment+port` at `(2,3,5)` and `(3,3,5)`), `--sim-rows 0`
for full `400k`-row simulation, `--fhe-top 0` for clear mode only, or
`--resume class_weight_runs/<timestamp>` to resume a stopped run. Nothing here
has been run yet.

## CIC-UNSW-NB15 feature-set screen

Completed run: `cicunswnb15-models/screen_runs/20261120_125444_465319/`.
Wall clock 12:54:44–12:55:53 (−03). Seed 0, stratified row split
268,749/89,583/89,583. No failed fits. The file has no capture id, so
these scores are an optimistic screen.

Every plaintext winner is depth 5. Test attack F1 is 0.9052 on the
four-column core (4 trees, benign false-positive rate 4.98%) and 0.9484
on the core plus `Fwd Seg Size Min` (4 trees, benign false-positive rate
2.65%). Length or the backward window on top of segment size does not
raise validation F1. Segment-size matrices keep that test F1 from 8 bits
down to 5. The core drops from 0.9053 at 8 bits to 0.8952 at 5 bits.

`Fwd Seg Size Min` is the column `FEATURES.md` flagged: value 32 is 81.4%
of benign flows and never an attack. The jump from 0.905 to 0.948 is that
code. The screen command remains:

```bash
cd cicunswnb15-models
python screen_feature_sets.py
```

## CIC-UNSW-NB15 FHE compile

Completed run: `cicunswnb15-models/fhe_runs/20261120_150220_660821/`.
Wall clock 15:02:20–16:50:11 (−03). CPU, seed 0, `p_error` 0.01. That report
used the previous pass rule, which also required simulation attack F1 and
the benign false-positive rate to stay within 0.005 of the clear score on
the same rows. All eight models failed. Every mean inference was above
0.70 seconds, from 1.187 seconds on `core+length+segment` to 4.323 seconds
on `core+window`. Four matrices also missed that simulation match. The
simulation-versus-clear gap is still recorded.

Completed 5-bit winner run: `cicunswnb15-models/fhe_runs/20261120_225308_898919/`.
Wall clock 22:53:08–00:24:44 (−03). CPU. Every winner was compiled at 5
bits. All eight still failed the 0.70-second inference gate. The fastest
was `core+length+segment`, 3 trees at depth 5, at 1.178 seconds.

Completed set 2: `cicunswnb15-models/fhe_runs/20261121_214929_955570/`.
Wall clock 21:49:29–23:06:16 (−03), 1 hour 17 minutes. CPU, 5 bits. 4 of
the 8 depth-below-5 forests passed the 0.70-second inference gate.

Completed set 3: `cicunswnb15-models/fhe_runs/20261122_010337_007840/`.
Wall clock 01:03:37–10:42:16 (−03), 9 hours 39 minutes. CPU, 5 bits. 11 of
the 56 remaining forests passed the 0.70-second inference gate. With the
5-bit winner run and set 2, all 72 forests now have a 5-bit FHE report.

Interrupted set 4: `cicunswnb15-models/fhe_runs/20261122_174542_799875/`.
Wall clock 17:45:42–20:31:11 (−03). CPU, 8 bits, all 72 forests. 14
finished, and all 14 failed the 0.70-second inference gate. The log stops
during compilation of `core+length`, 4 trees, depth 5. There is no
traceback. That forest's clear fit is in the log (validation attack F1
0.9296) and is not in the report. The 14 finished scores stand.

Set 5 is the other 58, starting at that unfinished forest and running
through `core+length+segment+window`, 5 trees, depth 5. The 14 took 2
hours 45 minutes, so the remainder is about 11 hours. The report is
rewritten after each forest. One model failing does not stop the next.
Run it on the dataset machine from `cicunswnb15-models/`.

Set 2, already compiled:

| Feature set | Trees | Depth | Validation F1 | Benign FPR |
|---|---:|---:|---:|---:|
| core | 4 | 3 | 0.8901 | 0.0576 |
| core+length | 3 | 4 | 0.9218 | 0.0393 |
| core+segment | 3 | 4 | 0.9470 | 0.0264 |
| core+window | 3 | 3 | 0.9135 | 0.0434 |
| core+length+segment | 3 | 4 | 0.9470 | 0.0264 |
| core+length+window | 4 | 4 | 0.9164 | 0.0444 |
| core+segment+window | 4 | 3 | 0.9253 | 0.0403 |
| core+length+segment+window | 4 | 3 | 0.9253 | 0.0403 |

```bash
cd cicunswnb15-models
python compile_screen_fhe.py --set 5 --bits 8 --device cpu
```

## CIC-UNSW-NB15 plaintext inference timing

`cicunswnb15-models/time_plaintext_models.py` fits all 144 quantized
models (72 shapes × 5-bit and 8-bit) at seed 0 and times single-record
clear inference (`fhe='disable'`) on the same 100 stratified test rows
used by `compile_screen_fhe.py`. Output is written to
`cicunswnb15-models/plaintext_runs/<timestamp>/`.

```bash
cd cicunswnb15-models
python time_plaintext_models.py
```

`--set 5` is the current command. `--set 1`, the default, refits each
plaintext winner from the screen above, checks the clear scores against
that report, compiles the selected bit width, scores FHE simulation on
the test rows, and times 100 real records.
Omitting `--bits` returns to the validation rule: the highest validation
attack F1, then the lower benign false-positive rate, then fewer bits.
That rule is 8 bits for `core`, `core+length`, `core+window`, and
`core+length+window`; 7 bits for `core+segment`, `core+segment+window`,
and `core+length+segment+window`; and 5 bits for `core+length+segment`.
`--only` names feature sets. The default is all eight winners.
`--sim-rows 10000` subsamples simulation; the default scores every test
row. Output is `fhe_runs/<local timestamp>/`.

Inference latency is the mean of the inference phase alone, with encrypt
and decrypt left out. Those two phases and their sum are recorded beside
it. One-time key generation is reported separately and is outside both
means. The same 100 stratified test rows, seed 0, are used for every
model. `p_error` is 0.01, the same value as the CIC-IDS-2018 forest compiles.

A winner compile passes when all of these hold:

- Refit clear validation and test attack F1 and benign false-positive rate
  are within 0.001 of `screen_runs/20261120_125444_465319/report.txt`.
- Clear attack F1 and simulation attack F1 are >= 0.70.
- Mean inference latency on 100 records is <= 0.70 seconds. Encrypt
  and decrypt are not part of that mean.

`--set 2` and any later explicit set skip the refit check for shapes that
are not quantized winners in the screen. They still record clear and
simulation scores. They pass on the F1 floor and the inference budget.

Simulation attack F1 and the benign false-positive rate are printed beside
the clear score on the same rows, including the signed difference. That
difference is recorded for the write-up and does not change the gate.
Real-FHE label mismatches on those 100 records are printed and do not
change the gate. The row split remains an optimistic screen. The protocol
is in `cicunswnb15-models/FEATURES.md`.

## Objective

Find a binary CIC-IDS-2018 model that classifies **anomaly vs benign** with:

- F1 score greater than 0.70.
- Real FHE end-to-end single-record latency no greater than 0.70 seconds.

Current scope decision: CIC-IDS-2018 `infilteration`/Infiltration traffic is
out of scope. It must be excluded from scoped evaluation, not relabeled as
benign. The primary held-out claim under evaluation is therefore Bot detection
against future benign traffic. Results must not be described as general
anomaly detection.

Do not use row-random validation as final evidence. It mixes flows from the
same capture days and attack sessions across train and test.

## Random-forest result

The completed CUDA suite is in:

`cicids2018-kdd-models/run_logs/20261028_110413/`

Key results:

- Best useful forest: 4 trees, depth 4, SVD 15.
  - FHE F1: 0.7206.
  - Real FHE end-to-end latency: 2.159 s in the training harness and
    1.762 s after reloading.
- Fastest notable model: 2 trees, depth 2, SVD 100.
  - FHE inference: 0.584 s after reloading.
  - End-to-end: 0.600 s.
  - FHE F1: only 0.2083.
- No forest configuration satisfies both targets.
- Each CUDA circuit still took approximately 8,133–8,226 seconds
  (about 2.26 hours) to compile.
- CUDA did not consistently improve runtime latency over CPU.

The SVD-100 model is fast because tree depth/node count dominates encrypted
tree inference. Most of its 100 inputs are not used by the shallow trees.

## First alternative-model screen: promising but not valid final evidence

Run:

`cicids2018-kdd-models/plaintext_experiment_runs/20261030_002931_248889/`

This used a row-random 70/15/15 split on about one million sampled flows.
Expanded compact-flow features produced:

- MLP-16 F1: 0.9389.
- MLP-8 F1: 0.9370.
- Logistic regression C=10 F1: 0.9307.
- Logistic regression C=1 F1: 0.9285.
- XGB, four depth-2 trees, F1: 0.9075.

These scores are not deployment evidence because each capture day contributed
flows to every split. They mainly demonstrate that the expanded flow features
are much more informative than the original seven-field/SVD representation.

## Capture-day validation: all supervised candidates failed

Committed supervised holdout results:

- Commit: `17025a2` (`more results`).
- Run:
  `cicids2018-kdd-models/plaintext_experiment_runs/20261030_004253_544870/`

Split:

- Train: six capture days through 2018-02-22.
- Validation: 2018-02-23 and 2018-02-28.
- Test: 2018-03-01 and 2018-03-02.
- No capture day appears in more than one split.

Test set:

- 60,777 benign flows.
- 17,516 `bot` flows.
- 5,655 `infilteration` flows (source dataset spelling).
- Attack prevalence: 27.6%.
- Always-predict-attack F1: 0.4326.

Float results:

- MLP-8: F1 0.4328.
- XGB, four depth-2 trees: F1 0.4326.
- LR C=1: F1 0.1021.
- LR C=10: F1 0.0985.

The MLP and XGB scores are effectively the always-attack baseline. The selected
quantized MLP detected nearly every attack but also flagged 98.84% of benign
flows. This is unusable.

Concrete ML quantized-clear tests at 5, 6, and 8 bits also failed. The best was
MLP-8 at F1 0.4347. Quantization is not the root cause because the float models
already fail.

No FHE circuit should be compiled from this run.

## Interpretation

The output remains binary, but the positive class contains different traffic
distributions: Bot, Infiltration, DoS, brute force, and others.

Capture-day validation asks whether the model works on future traffic without
seeing flows from the same capture session. In this dataset it also partly
becomes an unseen-attack-family test because some attacks occur on only one
day.

Two threat models must be evaluated separately:

1. **Known-family detection:** the attack family is represented during
   training, but test traffic comes from separate sessions/time blocks.
2. **Unknown-anomaly detection:** fitting does not use the held-out attack
   families; the model must identify deviations from benign traffic.

## Scope decision: exclude Infiltration

Decision made on 2026-10-30:

- Infiltration is not a supported attack type for the current project scope.
- `infilteration` rows (the source dataset spelling) must be removed from
  scoped quality metrics.
- They must not be counted as benign or used to make the supported model look
  better.
- Any resulting claim must say **Bot detection** or list the explicitly
  supported attack families, not “general anomaly detection.”

The pre-correction two-million-row run is commit `012aac3`:

`anomaly_experiment_runs/20261030_234551_431460/`

That report has no scoped Bot-vs-benign columns. Its known-family splitter
assigned blocks independently per label, and Infiltration remained inside the
known-family model. Leave its known-family F1 of 0.9058 out of current claims.

The corrected run is commit `7658050`:

`anomaly_experiment_runs/20261031_004057_494668/`

It uses the same 1,987,045-row sample and seed as `012aac3`. Two other
directories in that commit did not finish. `20261030_233818_174372` loaded all
16,233,002 rows and stopped. `20261031_003425_468997` stopped after cleaning
the two-million-row sample.

Corrected unknown-anomaly results at the 1% validation benign-FPR threshold,
with Infiltration removed from the score:

- PCA-32: Bot-vs-benign F1 0.9845, Bot recall 0.9845, future benign
  false-positive rate 0.45%. Infiltration recall on the same days is 3.85%.
  Unscoped test F1 remains 0.8534 because that score still includes
  Infiltration.
- Standard benign distance: Bot-vs-benign F1 0.9840, Bot recall 0.9845,
  future benign false-positive rate 0.48%. Infiltration recall is 3.49%.

PCA-8, PCA-16, robust distance, and both k-means models miss Bot at the 1%
budget. The 5% budget recovers Bot recall near 98.5% for PCA and standard
distance, with future benign false-positive rates of 4.0–4.8%.

Corrected known-family logistic regression, using one global 30-minute block
assignment. `cross_split_block_overlap_count` is 0. Infiltration's 14 blocks
are excluded:

- Float C=10 F1 0.9926. Float C=1 F1 0.9918.
- Concrete ML 5-bit clear C=1 F1 0.9761. C=10 F1 0.9747.

The printed per-label table is float C=10. Of 23,983 attack test rows, 18,864
are DDoS LOIC-HTTP (recall 99.78%). Bot support in that split is 2,001 rows,
all detected. FTP brute force (2,493) and SSH brute force (605) are fully
detected. Web brute force, XSS, and SQL injection have 14, 5, and 1 test rows.
The 5-bit per-label false-positive rate was absent from that report. The
latency benchmark records it for both compiled logistic regressions.

This sample repeats the earlier two-million-row draw. It confirms the corrected
metrics on that draw. An independent Bot capture is still required before
claiming botnet detection beyond this dataset.

Quality gates from the corrected run:

1. Scoped Bot-vs-benign F1 >= 0.70: pass.
2. Bot recall >= 0.70: pass.
3. Future benign false-positive rate <= 1% at the 1% threshold: pass for
   PCA-32 and standard benign distance.
4. Known-family logistic regression F1 >= 0.70 on disjoint blocks: pass,
   including 5-bit clear mode.
5. Infiltration reported separately and excluded from known-family fitting:
   pass.

## Current scripts

### `plaintext_model_experiments.py`

Location:

`cicids2018-kdd-models/plaintext_model_experiments.py`

Current shortlist:

- LR C=1.
- LR C=10.
- MLP-8.
- XGB with four depth-2 trees.

It supports capture-day holdout, per-label detection, Concrete ML
quantized-clear tests, and gated LR compilation. Every invocation creates a
new microsecond-timestamped directory under `plaintext_experiment_runs/`; old
reports are not overwritten.

Use `--no-compile-fhe` for validation-only runs. Its `--compile-fhe` path
uses the capture-day split, whose supervised models failed. It is not the
known-family latency run.

### `anomaly_model_experiments.py`

Location:

`cicids2018-kdd-models/anomaly_model_experiments.py`

This is the quality experiment. It is separate from the existing supervised
trainer and writes unique runs under `anomaly_experiment_runs/`. The corrected
two-million-row run has already passed the quality gates above.

Unknown-anomaly protocol:

- Fit preprocessing and models using benign training traffic only.
- Select thresholds using only benign traffic from later validation days.
- Test on complete future capture days containing Bot and Infiltration.
  Existing reports retain both labels for scientific traceability; scoped
  Bot metrics must exclude Infiltration explicitly.
- Evaluate thresholds targeting 1% and 5% benign false-positive rates.
- Models:
  - PCA reconstruction error with 8, 16, and 32 components.
  - Standardized benign distance.
  - Robust median/MAD benign distance.
  - One- and four-centroid benign distance.

Known-family protocol:

- Build 30-minute capture blocks.
- Exclude unsupported Infiltration traffic.
- Include only remaining attack labels with at least three distinct blocks.
- Give each complete block one global train/validation/test assignment, so
  benign and attack rows from the same period cannot cross splits.
- Test LR C=1 and C=10 in float and Concrete ML 5-bit clear mode.
- Report labels excluded because they do not have enough independent blocks.

This script deliberately does not compile FHE circuits. The latency benchmark
for every qualified model is `qualified_fhe_benchmark.py`.

### `qualified_fhe_benchmark.py`

Location:

`cicids2018-kdd-models/qualified_fhe_benchmark.py`

Benchmarks the four models that passed
`anomaly_experiment_runs/20261031_004057_494668`:

- `standard_benign_distance` at the 1% validation benign-FPR threshold.
- `pca_reconstruction_32` at that same threshold.
- `known_lr_c1` and `known_lr_c10` at 5 bits.

Distance and PCA are custom arithmetic circuits. The logistic regressions use
Concrete ML. The report is rewritten after each model. `--only` repeats a
subset. `--sample-rows 0` is refused. Each run writes a new directory under
`qualified_fhe_runs/`.

End-to-end latency is the mean of encrypt + inference + decrypt. One-time key
generation is reported separately and is outside that mean.

A distance or PCA circuit passes when all of these hold:

- Quantized-clear scoped Bot F1 and Bot recall are >= 0.70.
- Quantized-clear future benign false-positive rate is <= 1%.
- Simulation scoped Bot F1 and Bot recall are >= 0.70.
- Mean end-to-end latency on 100 records is <= 0.70 seconds.

A logistic regression passes when clear test F1 and simulation F1 are >= 0.70
and mean end-to-end latency is <= 0.70 seconds. On the corrected quality run
that test mass was mostly DDoS LOIC-HTTP, plus Bot, FTP brute force, and SSH
brute force.

The default 2,000,000-row sample should reproduce float Bot F1 near 0.9840
for distance and 0.9845 for PCA-32, and clear 5-bit test F1 near 0.9761 for
`known_lr_c1` and 0.9747 for `known_lr_c10`. Those matches are recorded. The
pass/fail decision uses the compiled circuit.

### `score_known_lr_unsampled_test.py`

Location:

`cicids2018-kdd-models/score_known_lr_unsampled_test.py`

Scores `known_lr_c1` and `known_lr_c10` on the flows the source-run coin flip
left out of the original 28 test blocks. The plaintext estimators were not
saved, so the script refits the float model and the 5-bit clear model on the
source training blocks, using the saved preprocessor and the frozen 5-bit
thresholds. FHE scores are simulation of the saved circuits. There is no new
parameter search and no real encrypt / inference / decrypt. Training blocks
and the sampled test rows are not scored.

The completed run is the unsampled test-block rescore below. Do not repeat it.

## Qualified FHE result

Completed CUDA run:

`cicids2018-kdd-models/qualified_fhe_runs/20261031_170906_440932/`

Same 1,987,045-row sample as `20261031_004057_494668`. Float and 5-bit clear
scores match that report to about 1e-5. Wall clock 17:09–17:57 (−03).

Passing models: `known_lr_c1` and `known_lr_c10`. Describe them as
known-family detection on disjoint 30-minute blocks.

- `known_lr_c1`: clear F1 0.9761, simulation F1 0.9746, benign false-positive
  rate 0.80%, mean end-to-end 0.0156 s. Frozen threshold 0.667279.
- `known_lr_c10`: clear F1 0.9747, simulation F1 0.9737, benign false-positive
  rate 0.88%, mean end-to-end 0.0157 s. Frozen threshold 0.821242.

`known_lr_c1` is the stronger model. Of 23,983 attack test rows, 18,864
(78.7%) are DDoS LOIC-HTTP. The sampler kept each of the 16,233,002 source
rows with probability 0.123206, so the share follows the dataset's flow
counts. The
published dataset has 576,191 LOIC-HTTP flows from about 65 minutes on
2018-02-20 (10:12–11:17). The split puts one block of each included family in
test, preferring the latest block. That LOIC-HTTP block is about 153,000 raw
flows. HOIC, 686,012 flows and the largest attack class, stays out because it
has only two blocks.

Clear recall for `known_lr_c1`: Bot 2,001/2,001, FTP brute force 2,493/2,493,
SSH brute force 605/605, LOIC-HTTP 99.63%, web brute force 8/14, XSS 2/5,
SQL injection 0/1. The Bot rows are a later block of the Friday 2018-03-02
capture. An independent Bot recording is still required before calling this
botnet detection beyond CIC-IDS-2018.

The Bot circuits fail. Both still match the float quality run.

- `standard_benign_distance`: quantized threshold 0, so every non-negative
  score is an attack. Quantized and simulation Bot F1 are 0.3659. Benign
  false-positive rate is 100%. Mean end-to-end 0.844 s.
- `pca_reconstruction_32`: quantized-clear Bot F1 0.9840, recall 0.9845,
  benign false-positive rate 0.48%. Simulation Bot F1 0.7603, recall 0.9818,
  benign false-positive rate 17.3%. Mean end-to-end 9.834 s. Latency is the
  only formal gate failure. The anomaly gate does not score simulation benign
  false-positive rate.

There is no FHE Bot-detection result against future benign traffic. Do not
rerun the benchmark, and do not rescore distance or PCA on more rows.

## Unsampled test-block rescore

Completed run:

`cicids2018-kdd-models/qualified_fhe_runs/20261103_232756_062792_unsampled_test/`

Wall clock 2026-11-03 23:27 to 2026-11-04 01:36 (−03). Same coin flip as
`20261031_170906_440932`: probability 0.123206, 1,998,881 sampled source
rows, cleaned sample 1,987,045. The split replay has 130/29/28 blocks and
`cross_split_block_overlap_count` 0. Refitting both logistic regressions on
the 1,438,231 replayed training rows reproduced the published 5-bit clear F1
with delta 0 (`known_lr_c1` 0.976132, `known_lr_c10` 0.974651).

Scored rows are the 1,136,774 cleaned flows inside the original 28 test
blocks that the coin flip skipped. That is 7.11 times the 159,917 sampled
test rows; the expected ratio at this probability is 7.12. Attack prevalence
is 15.0%. Of 170,177 attack rows, 132,909 (78.1%) are DDoS LOIC-HTTP.

Float thresholds were refit on the replayed validation blocks. The 5-bit
thresholds stayed frozen. `known_lr_c1` threshold 0.667279:

- Float: F1 0.9925, benign false-positive rate 0.22%. Float threshold
  0.626061.
- 5-bit clear: F1 0.9767, benign false-positive rate 0.79%.
- FHE simulation: F1 0.9767, benign false-positive rate 0.79%.

`known_lr_c10` threshold 0.821242:

- Float: F1 0.9932, benign false-positive rate 0.21%. Float threshold
  0.735486.
- 5-bit clear: F1 0.9752, benign false-positive rate 0.86%.
- FHE simulation: F1 0.9752, benign false-positive rate 0.86%.

Simulation matches 5-bit clear at four decimals for both models. The only
printed per-label gap is `known_lr_c1` on LOIC-HTTP: clear recall 0.9970,
simulation recall 0.9969.

Per-label support: benign 966,597, Bot 14,073, FTP brute force 18,476, SSH
brute force 4,625, LOIC-HTTP 132,909, web brute force 74, XSS 20. SQL
injection has no unsampled row in these blocks; its only cleaned test row
was in the sampled set. Bot, FTP brute force, and SSH brute force recall are
1.0 in float, 5-bit clear, and simulation for both models. Web brute force
recall is 28/74 in every mode. XSS recall is 8/20, except `known_lr_c10` at
5 bits and in simulation, where it is 11/20.

Both models were scored in one streaming pass, 6,571.7 seconds, about 174
rows/s. The 100-record end-to-end latencies stay 0.0156 s and 0.0157 s.

The published F1 remains the score on the 159,917 sampled test rows. This
run is the rest of those same blocks. The Bot rows are still the held-out
block of the Friday 2018-03-02 capture. Do not repeat this rescore.

## Next action

Run the refactored CIC-IDS-2018 feature-set screen, FHE compile, and plaintext
timing suite on the dataset machine from `cicids2018-kdd-models/` (see commands
at the top of this file). For prior known-family LR / anomaly evaluations on the
disjoint 30-minute block split, cite the completed runs in
`qualified_fhe_runs/20261031_170906_440932` (scripts archived under
`cicids2018-kdd-models/legacy/`).

The radio screen finished in
`netslab-5g-oran-idd/screen_runs/20261107_155459_423954`. No model cleared
the scenario-holdout gate. Binary F1 values near 0.9589 match always-attack
on a test set of 6,532 rows (6,016 attack, 516 benign). The lowest benign
false-positive rate is 0.655 (`delta`, 20 trees, depth 4). Do not compile
that screen again.

The Zeek aggregate was read on 2026-11-07: `Network_Dataset.csv`, 227.2 MB,
1,723,817 rows, 26 columns, label `attack_category`. The columns are Zeek
conn fields (`uid`, `src_ip`, `src_port`, `dst_ip`, `dst_port`, `proto`,
`service`, `duration`, byte and packet counts, `conn_state`, `history`,
`community_id`) plus `attack_category`, `attack_type`, and file/HTTP flags.
There is no `ts` and no pcap name, so the run stopped. `duration` is flow
length. `attack_type` names the variant, not the capture. A row-random split
is refused. Do not rerun `screen_network_benchmark.py` on this summary.
Re-extracting Zeek per pcap is a different job, and those features are not
the E2 input.

`Lower_Layer_Data.db` stores `pmi` as the text `(0, 0)` on every row. The
radio loader reads the first number, keeps `ue_id`, drops `rnti`, and uses
`attack_subcategory` as the capture subtype. Quantized trees, forests,
boosting, and the MLP are not written with joblib. Their scores still go to
the result tables. The one-byte `*_q*.joblib` files in the finished radio
run are truncated saves from the earlier pickling error.

The radio screen is plaintext and Concrete ML quantized-clear. Task A is
binary. Task B scores 3-class (`Benign` / high-rate / low-rate) and the six
Version 2 categories. `--compile-fhe` compiles one binary `load` or `delta`
linear model, or one tree of depth at most 4. Forests, XGBoost, and the
quantized MLP are accuracy screens. The Zeek script does not compile.
A row-random split is refused. If the summary table cannot name capture
scenarios, rerun the radio screen with `--lower-layer-dir` pointed at the
per-scenario `lower_layer` text files.

CIC-IDS-2018 is unchanged. An independent Bot recording is still required
before calling this botnet detection beyond CIC-IDS-2018. There is still no
passing FHE circuit for Bot detection against future benign traffic.

Full-data loading remains unsafe under the 20 GiB RAM cap.
`anomaly_model_experiments.py --sample-rows 0` and
`qualified_fhe_benchmark.py --sample-rows 0` must not be used. The earlier
full load, `anomaly_experiment_runs/20261030_233818_174372`, read all
16,233,002 rows and stopped.

## Repository state at handoff

- Existing result directories and reports have been preserved.
- The corrected two-million-row quality run is complete and passes gates 1–5.
- The qualified FHE benchmark has been run on CUDA. `known_lr_c1` and
  `known_lr_c10` pass. Distance and PCA fail.
- The unsampled rescore has been run. On the other 1,136,774 flows in the
  original 28 test blocks, both logistic regressions stay above F1 0.97 in
  float, 5-bit clear, and FHE simulation. The published F1 is still the
  sampled test.
- Experiments are executed outside this workspace. The CIC-IDS-2018 CSV files
  are not stored in the repository.

## Ciphertext payload size limits measurement

`measure_ciphertext_sizes.py` (at the `ppml-5g/` root) measures exact serialized
TFHE input and output ciphertext sizes (`len(client.quantize_encrypt_serialize(...))`
and `len(server.run(...))`) across the 5-bit and 8-bit model limits:

```bash
python measure_ciphertext_sizes.py
```

- Automatically scans `*/fhe_runs/*/fhe/**/cpu/` for saved `client.zip` +
  `server.zip` artifacts (created by `gpu_utils.save_fhe_model()` and kept on
  disk on the benchmark host; absent here only because `*.zip` is gitignored).
  In default `--mode limits`, measures the boundary circuits spanning min/max
  feature counts (`4` vs. `7`), tree counts (`2` vs. `4`/`5`), and every
  distinct 5-bit/8-bit TFHE parameter set across `PASS` and `FAIL` regimes
  (pass `--mode all-saved` to sweep all saved circuits).
- If no saved zips exist on disk (or `--compile-limits` is passed), falls back
  to compiling the 8 exact NSL-KDD boundary circuits (`Train.txt` / `Test.txt`,
  `p_error=0.01`, `device='cpu'`).
- Writes `ciphertext_size_runs/<timestamp>/{report.txt,results.csv,run.log}`.
