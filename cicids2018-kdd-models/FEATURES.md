# CSE-CIC-IDS-2018 features for a benign-vs-anomaly forest

`CIC-IDS-2018/` holds the ten daily CICFlowMeter exports: `16,232,943` data rows
across `80` columns (`84` on Tuesday `20-02-2018`, which also exports `Flow ID`,
`Src IP`, `Src Port`, and `Dst IP`). Per `STATUS.md`, `Infilteration`
(`161,934` rows, `1.0%` of the raw export) is out of scope and is removed before
splitting rather than relabeled as benign. That leaves `16,071,009` scoped rows
before numeric cleaning (`13,484,708` benign, `83.9%`; `2,586,301` attack across
`13` families, `16.1%`). Because loading and compiling all sixteen million rows
exceeds the `20 GiB` RAM cap and turns each Concrete ML calibration pass into a
multi-hour job, the scripts draw a deterministic `2,000,000`-row stratified
sample (`SEED = 0`) after cleaning.

The task is binary. Code `0` is benign (`83.9%` of scoped traffic). Codes `1–13`
are anomaly (`16.1%`). Keep the `14` family codes for stratified sampling,
stratified splitting, and per-family recall even though the forest target is
code `0` against codes `1–13`.

| Code | Canonical name | Raw CSV `Label` | Flows | Share of scoped attacks |
|---:|---|---|---:|---:|
| 0 | `Benign` | `Benign` | 13,484,708 | — |
| 1 | `DDoS_HOIC` | `DDOS attack-HOIC` | 686,012 | 26.52% |
| 2 | `DDoS_LOIC_HTTP` | `DDoS attacks-LOIC-HTTP` | 576,191 | 22.28% |
| 3 | `DoS_Hulk` | `DoS attacks-Hulk` | 461,912 | 17.86% |
| 4 | `Bot` | `Bot` | 286,191 | 11.07% |
| 5 | `FTP_BruteForce` | `FTP-BruteForce` | 193,360 | 7.48% |
| 6 | `SSH_BruteForce` | `SSH-Bruteforce` | 187,589 | 7.25% |
| 7 | `DoS_SlowHTTPTest` | `DoS attacks-SlowHTTPTest` | 139,890 | 5.41% |
| 8 | `DoS_GoldenEye` | `DoS attacks-GoldenEye` | 41,508 | 1.60% |
| 9 | `DoS_Slowloris` | `DoS attacks-Slowloris` | 10,990 | 0.42% |
| 10 | `DDoS_LOIC_UDP` | `DDOS attack-LOIC-UDP` | 1,730 | 0.07% |
| 11 | `BruteForce_Web` | `Brute Force -Web` | 611 | 0.02% |
| 12 | `BruteForce_XSS` | `Brute Force -XSS` | 230 | 0.01% |
| 13 | `SQL_Injection` | `SQL Injection` | 87 | 0.00% |

`DDoS_HOIC`, `DDoS_LOIC_HTTP`, and `DoS_Hulk` account for `66.7%` of all scoped
attacks. A single binary F1 follows those volumetric floods, so every run records
per-family recall for all `13` attack families in CSV output and prints
`Bot`, `DoS_Slowloris`, `DDoS_LOIC_UDP`, `BruteForce_Web`, `BruteForce_XSS`,
and `SQL_Injection` inline in `run.log` and `report.txt`.

Tree count, depth, and bit width follow the same two-stage protocol as
`cicunswnb15-models`, widened to include `2` trees and depth `2`: plaintext
forests try every tree count in `2, 3, 4, 5` and every depth in `2, 3, 4, 5`
(`16` shapes per feature set, `128` forests across the `8` feature sets).
Quantization is a second pass on the validation winner of each feature set from
`8` bits down to `5`. Including `2` trees and depth `2` probes the shallow
region (`3` and `7` internal nodes per tree) where Concrete ML encrypted tree
inference stays comfortably inside the `0.70 s` latency budget.

## Experiment order

1. Stream the CSV files under `CIC-IDS-2018/` in `200,000`-row chunks reading
   only the seven candidate columns plus `Flow Duration` and `Label`. Drop
   repeated mid-file header rows (`Label == "Label"`), drop out-of-scope
   `Infilteration` rows, coerce numeric fields, replace `±inf` with `NaN`
   (`Flow Byts/s` and `Flow Pkts/s` divide by zero on ~`0.47%` of zero-duration
   rows), and drop rows with `NaN`, negative `Flow Duration` or negative
   `Fwd IAT Min` (clock-skew artifacts down to `-9.36×10^11` µs), or `Dst Port`
   outside `0..65535`. Store the cleaned stream as compact `float32` + `int8`
   arrays and draw a stratified `2,000,000`-row sample at `SEED = 0`
   (`--sample-rows 2000000`; `<= 0` is refused under the `20 GiB` RAM cap).
2. Drop columns that are identifiers, constants, near-zeros, or exact copies
   before the split:
   - Identifiers and timestamps: `Flow ID`, `Src IP`, `Src Port`, `Dst IP`,
     `Timestamp`.
   - Eight identical-zero columns: `Bwd PSH Flags`, `Bwd URG Flags`,
     `Fwd Byts/b Avg`, `Fwd Pkts/b Avg`, `Fwd Blk Rate Avg`, `Bwd Byts/b Avg`,
     `Bwd Pkts/b Avg`, `Bwd Blk Rate Avg`.
   - Near-zero flags and burst timers: `Fwd URG Flags` and `CWE Flag Count`
     (`99.98%` zero), `FIN Flag Cnt` (`99.60%` zero, binary AUC `0.503`),
     `SYN Flag Cnt` and `Fwd PSH Flags` (`96.39%` zero, binary AUC `0.525`),
     `URG Flag Cnt` (`95.90%` zero, binary AUC `0.501`), plus the four `Active`
     and four `Idle` columns (class medians `0`, binary AUC `0.521–0.555`).
   - Exact duplicates in this CICFlowMeter export: `Subflow Fwd Pkts` (`Tot Fwd Pkts`),
     `Subflow Bwd Pkts` (`Tot Bwd Pkts`), `Subflow Fwd Byts` (`TotLen Fwd Pkts`),
     `Subflow Bwd Byts` (`TotLen Bwd Pkts`), `Fwd Seg Size Avg` (`Fwd Pkt Len Mean`),
     `Bwd Seg Size Avg` (`Bwd Pkt Len Mean`), `Fwd PSH Flags` (`SYN Flag Cnt`),
     `CWE Flag Count` (`Fwd URG Flags`), and `ECE Flag Cnt` (`RST Flag Cnt`).
3. Split the `2,000,000` sampled rows `60/20/20` (`1,200,000` / `400,000` /
   `400,000`), stratified on the `14` label codes, at `SEED = 0`. Matching
   `cicunswnb15-models`, this is a row split so every attack family appears in
   train, validation, and test; flows from the same capture day and attack
   session sit on both sides, so these scores are an optimistic screen for
   comparing feature sets and FHE forest shapes on equal footing (see `STATUS.md`
   for capture-day and disjoint time-block caveats).
4. Build eight feature matrices: the four-column behavioral core plus every
   subset of the three header/stack/port add-ons (`core`, each add-on alone,
   each pair, and all three). The add-ons are `Fwd Seg Size Min`,
   `Init Fwd Win Byts`, and `Dst Port`.
5. Transform every matrix the same way. Apply `log1p(clip(x, 0, None))` to
   `Flow Byts/s`, `TotLen Bwd Pkts`, `Flow Pkts/s`, `Fwd IAT Min`, and
   `Dst Port`. Leave `Fwd Seg Size Min` and `Init Fwd Win Byts` unchanged. Fit
   `MinMaxScaler` on the training rows of that matrix, then clip validation and
   test to `[0, 1]`.
6. Fit a plaintext forest at each tree count in `2, 3, 4, 5` and each depth in
   `2, 3, 4, 5` (`class_weight="balanced"`, `max_features=1.0`, `SEED = 0`).
   Choose the winner per feature set on validation attack F1; ties go to lower
   benign false-positive rate, fewer trees, then shallower depth. Score each
   winner on the test rows after that choice.
7. Refit each winner at `8, 7, 6, 5` bits in Concrete ML and predict in the
   clear (`fhe="disable"`). Choose a bit width from validation rows only. Record
   attack F1, precision, recall, benign false-positive rate, and all `13`
   per-family recalls. The script is `screen_feature_sets.py`.
8. Compile winners (or explicit sets) with `compile_screen_fhe.py`, verify clear
   reproduction against the screen report, score FHE simulation on test rows,
   and time `100` real encrypted records (`encrypt`, `server.run`, `decrypt`).
   `time_plaintext_models.py` times all `256` clear quantized models (`128`
   shapes × `5` and `8` bits) on the same `100` test records. The commands and
   pass rule are in `STATUS.md`.

## How a column earned a place

1. **Single-feature and multi-cut separation across all 13 scoped families.**
   Weighted Mann–Whitney AUC (folded so `0.5` is chance) and 5-bit stress checks
   were measured on an `811,311`-row clean stratified profile (`always-attack`
   F1 at `16.09%` attack prevalence is `0.277`). Unlike `CIC-UNSW-NB15`, where
   nearly all attacks share low backward packet rate, `CSE-CIC-IDS-2018` mixes
   zero-payload packet floods (`Bot`, `DDoS_HOIC`, `FTP_BruteForce`,
   `DoS_Slowloris`) with payload-heavy HTTP/SSH attacks (`DDoS_LOIC_HTTP`,
   `DoS_Hulk`, `DoS_GoldenEye`, `SSH_BruteForce`) and places volumetric floods
   above benign packet rate while slowloris/HTTP floods sit below it. A tree of
   depth `3–5` needs complementary rate, volume, and inter-arrival axes rather
   than copies of one rate column.
2. **Low-bit survival after cheap monotone compression.** Rates, byte totals,
   inter-arrival times, and port numbers span five to nine orders of magnitude;
   raw `MinMaxScaler` collapses `99%+` of rows into code `0` at `5` bits (F1
   `0.278–0.337`). `log1p` after zero-flooring restores usable codes across all
   `32` bins.
3. **Low redundancy inside the core.** Pairwise Spearman `|r|` (measured on
   `5,000` benign + `5,000` weighted attack flows) stays at or below `0.69`
   across all four core columns, avoiding the `|r| >= 0.95` clusters among
   `Flow Duration` / `Flow IAT Mean` / `Flow IAT Max` / `Fwd Pkts/s` and among
   `TotLen Fwd Pkts` / `Fwd Pkt Len Max` / `Fwd Pkt Len Mean`.
4. **Explicit isolation of stack/header/port fingerprints.** `Fwd Seg Size Min`,
   `Init Fwd Win Byts`, and `Dst Port` encode OS TCP header options, attacker
   socket window constants, and target service ports (`21`, `22`, `80`, `8080`
   vs `53`, `443`, `445`, `3389`). Keeping them out of `core` and sweeping all
   seven subsets measures how much shallow-tree accuracy comes from traffic
   behavior versus testbed constants.

## Hypothesis: four behavioral core columns

Numbers below are from the `811,311`-row clean weighted profile (`16.09%`
scoped attack prevalence; always-attack F1 `0.277`).

| Column | Transform | Benign median | Attack median | Binary AUC | 5-bit 1-cut F1 | Benign FPR |
|---|---|---:|---:|---:|---:|---:|
| `Flow Byts/s` | `log1p` | 1,160 | 0 | 0.746 | 0.488 | 23.2% |
| `TotLen Bwd Pkts` | `log1p` | 127 | 0 | 0.684 | 0.438 | 29.9% |
| `Flow Pkts/s` | `log1p` | 104.4 | 364.4 | 0.541 | 0.322 | 55.3% |
| `Fwd IAT Min` | `log1p` | 26 | 520 | 0.665 | 0.426 | 23.5% |

Together, a 4-tree 5-bit forest on these four columns alone reaches validation
F1 `~0.79` at depth `3` (benign FPR `~6.8%`) and `~0.90` at depth `5` (benign
FPR `~2.9%`), compared with `0.7206` at depth `4` for the legacy 7-field
one-hot + SVD-15 pipeline.

### `Flow Byts/s`, with `log1p`

Payload throughput (`(TotLen Fwd Pkts + TotLen Bwd Pkts) / Flow Duration`) is
the strongest single behavioral separator (binary AUC `0.746`). Empty-payload
handshake floods (`Bot`, `DDoS_HOIC`, `DoS_Slowloris`, `FTP_BruteForce`) have
median `0 B/s`, while slow HTTP and web attacks sit well below normal web/DNS
transfers (`DoS_SlowHTTPTest` `23.2`, `BruteForce_Web` and `BruteForce_XSS`
`33.5`, `DoS_GoldenEye` `120.9`, `SQL_Injection` `192.8`, `DDoS_LOIC_HTTP`
`514.4` vs benign `1,160`). Raw min–max scaling up to `1.23×10^9` collapses F1
to `0.279` at `5` bits; `log1p` lifts a single 5-bit cut (`code == 0`) to F1
`0.488`, recall `0.710`, benign FPR `23.2%`. Family AUC is `0.885` on
`FTP_BruteForce` and `DoS_SlowHTTPTest`, `0.863` on `DoS_Hulk`, and `0.707–0.726`
on `DDoS_HOIC`, `DDoS_LOIC_HTTP`, `DoS_GoldenEye`, `DoS_Slowloris`, and
`SQL_Injection`.

### `TotLen Bwd Pkts`, with `log1p`

Total backward payload bytes (binary AUC `0.684`; exact duplicate of
`Subflow Bwd Byts`, Spearman `+1.00` with `Bwd Pkt Len Max` and `+0.97` with
`Bwd Pkt Len Mean`) distinguishes one-way floods from bidirectional sessions.
Nine of the `13` attack families have median `0` backward bytes (`Bot`,
`DDoS_HOIC`, `DDoS_LOIC_UDP`, `DoS_Hulk`, `DoS_Slowloris`, `DoS_SlowHTTPTest`,
`FTP_BruteForce`, `BruteForce_Web`, `BruteForce_XSS`), whereas `DDoS_LOIC_HTTP`
(`964`), `DoS_GoldenEye` (`662`), `SQL_Injection` (`388`), and `SSH_BruteForce`
(`2,665`) elicit full server responses. After `log1p`, a single 5-bit cut reaches
F1 `0.438` (recall `0.714`, FPR `29.9%`). Spearman correlation with `Flow Byts/s`
is `+0.69`.

### `Flow Pkts/s`, with `log1p`

Packet rate looks flat to a single threshold (binary AUC `0.541`) only because
benign flows sit in the middle (`104.4 pkts/s`) while attacks split cleanly into
two opposite regimes:
- Fast volumetric/handshake floods: `FTP_BruteForce` (`1.00×10^6`),
  `DoS_SlowHTTPTest` (`6.67×10^5`), `Bot` (`2,222`), `DDoS_LOIC_UDP` (`1,023`),
  `DDoS_HOIC` (`479.6`).
- Slow application/HTTP attacks: `DoS_Slowloris` (`0.17`), `DoS_GoldenEye`
  (`1.03`), `SQL_Injection` (`1.73`), `DDoS_LOIC_HTTP` (`3.81`),
  `BruteForce_Web` (`4.50`), `BruteForce_XSS` (`5.78`).

Per-family AUC reflects that separation: `0.988` on `FTP_BruteForce`, `0.985` on
`DoS_SlowHTTPTest`, `0.837` on `DoS_GoldenEye`, `0.832` on `DoS_Slowloris`,
`0.825` on `DDoS_LOIC_HTTP`, and `0.746` on `SSH_BruteForce`. In a tree of depth
`>= 3`, two cuts bracket benign packet rate and unlock jump from depth-2 F1
`0.49` to depth-3 F1 `0.79`. `Flow Pkts/s` is nearly orthogonal to `Flow Byts/s`
(Spearman `+0.04`) and represents the entire `{Flow Pkts/s, Fwd Pkts/s,
Flow IAT Mean, Flow IAT Max, Flow Duration}` cluster (`|r| >= 0.98`).

### `Fwd IAT Min`, with `log1p`

Minimum forward inter-arrival time (`26 µs` benign median vs `520 µs` attack
median; binary AUC `0.665`) captures pacing regularity that packet rate misses:
benign bursts include back-to-back TCP segments (`26 µs`), whereas scripted
HTTP/botnet loops space requests by hundreds to thousands of microseconds
(`Bot` `421 µs`, `DDoS_LOIC_HTTP` `492 µs`, `DDoS_HOIC` `2,549 µs`, `DoS_Hulk`
`8,022 µs`). Family AUC exceeds `0.68` on `11` of the `13` families (`0.846` on
`FTP_BruteForce` and `DoS_SlowHTTPTest`, `0.828` on `DoS_Hulk`, `0.826` on
`DDoS_LOIC_UDP`, `0.811` on `DDoS_HOIC`). Spearman correlation is `-0.43` with
`Flow Byts/s`, `-0.23` with `TotLen Bwd Pkts`, and `-0.55` with `Flow Pkts/s`.

## Hypothesis: the three add-ons, in every subset

### `Fwd Seg Size Min`, unchanged (`segment`)

Minimum forward header length takes nine even integers from `0` to `44` (`8` for
UDP, `20` for bare TCP headers, `32` for Linux TCP headers with timestamps, `40`
for option-laden SYN flows). At `5` bits every observed header class still maps
to distinct codes (`AUC = 0.777`, single-cut 5-bit F1 `0.498` at benign FPR
`3.9%` for `value > 28`). Linux-originated attacks (`DoS_Hulk`, `SSH_BruteForce`,
`DoS_GoldenEye`, `DoS_Slowloris` at `32`; `FTP_BruteForce`, `DoS_SlowHTTPTest` at
`40`) separate with family AUC `0.978–0.998`, whereas Windows-originated tools
(`DDoS_HOIC`, `DDoS_LOIC_HTTP`, `Bot` at `20`) match the dominant benign TCP
header (`20`).

### `Init Fwd Win Byts`, unchanged (`window`)

Initial TCP forward window (`-1` on UDP/non-TCP flows, up to `65,535`; binary
AUC `0.730`, single-cut 5-bit F1 `0.498` at benign FPR `6.8%`). Raw values beat
`log1p` in 5-bit forests (`d4` F1 `0.810` vs `0.671` beside `core`) because key
attacker socket fingerprints sit apart in linear window space (`32,738` on
`DDoS_HOIC` with `0` benign flows; `26,883` on Linux `FTP_BruteForce`,
`DoS_SlowHTTPTest`, `SSH_BruteForce`, `DoS_GoldenEye`, `DoS_Slowloris`; `65,535`
on `DDoS_HOIC`), while `log1p` compresses `8,192–65,535` into the top five
5-bit codes.

### `Dst Port`, with `log1p` (`port`)

Replacing the legacy `64,539`-column one-hot port encoding with a single
`log1p(Dst Port)` input (`0..65,535` → `[0, 11.09]`) places the major testbed
ports into separate 5-bit bins: `21`/`22` (FTP/SSH attacks) at code `9`, `53`
(benign DNS, `4.0M` flows) at code `11`, `80` (HTTP) at code `12`, `443`/`445`
(benign HTTPS/SMB, `2.7M` flows) at code `17`, `3389` (benign RDP, `1.8M` flows)
at code `23`, and `8080` (`Bot`, `284k` flows) at code `25`. Including `port` as
an explicit add-on measures how much shallow depth-2 accuracy and rare web-attack
recall (`BruteForce_Web`, `BruteForce_XSS`, `SQL_Injection`) rely on service
port numbers rather than flow behavior.

## Columns left out

| Columns | Reason |
|---|---|
| `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Timestamp` | Session/host/time identifiers (`Flow ID` and IPs only exist in Tuesday's 84-column CSV). |
| `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Byts/b Avg`, `Fwd Pkts/b Avg`, `Fwd Blk Rate Avg`, `Bwd Byts/b Avg`, `Bwd Pkts/b Avg`, `Bwd Blk Rate Avg` | Eight columns, identically `0` on every row. |
| `Subflow Fwd Pkts`, `Subflow Bwd Pkts`, `Subflow Fwd Byts`, `Subflow Bwd Byts`, `Fwd Seg Size Avg`, `Bwd Seg Size Avg`, `Fwd PSH Flags`, `CWE Flag Count`, `ECE Flag Cnt` | Exact duplicates of `Tot Fwd Pkts`, `Tot Bwd Pkts`, `TotLen Fwd Pkts`, `TotLen Bwd Pkts`, `Fwd Pkt Len Mean`, `Bwd Pkt Len Mean`, `SYN Flag Cnt`, `Fwd URG Flags`, and `RST Flag Cnt`. |
| `Fwd URG Flags`, `FIN Flag Cnt`, `SYN Flag Cnt`, `URG Flag Cnt`, `PSH Flag Cnt`, `RST Flag Cnt` | Binary flags in `{0, 1}` with single-split 5-bit F1 `0.277–0.287` (`AUC 0.500–0.526`). |
| `Active Mean`, `Active Std`, `Active Max`, `Active Min`, `Idle Mean`, `Idle Std`, `Idle Max`, `Idle Min` | Over `95%` zero, both class medians `0`, binary AUC `0.521–0.555`. |
| `Fwd Pkts/s`, `Flow IAT Mean`, `Flow IAT Max`, `Flow Duration`, `Fwd IAT Mean` | Spearman `\|r\|` of `0.84–1.00` with `Flow Pkts/s`. |
| `TotLen Fwd Pkts`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Size Avg`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean` | Spearman `\|r\|` of `0.80–1.00` with `Flow Byts/s` and `TotLen Bwd Pkts`. |
| `Down/Up Ratio`, `Protocol`, `ACK Flag Cnt`, `Init Bwd Win Byts` | Weaker than the chosen four behavioral axes (`Down/Up Ratio` has both medians `0` and binary AUC `0.530`; `Init Bwd Win Byts` is `-1` on `50%+` of rows with AUC `0.570`). |

## What the scripts write

- `screen_feature_sets.py` writes `screen_runs/<local timestamp>/`: `run.log`,
  `arguments.json`, `status.json`, `split_counts.csv`, `plaintext.csv` (`128`
  validation fits), `winners.csv` (`8` winners), `plaintext_test.csv`,
  `quantized.csv` (`8, 7, 6, 5` bits on validation and test), and `report.txt`.
- `compile_screen_fhe.py` writes `fhe_runs/<local timestamp>/`: `run.log`,
  `arguments.json`, `status.json`, `sample_index.json`, `report.txt`,
  `results.csv`, per-model `latency_<shape>.json`, and compiled circuits under
  `fhe/`.
- `time_plaintext_models.py` writes `plaintext_runs/<local timestamp>/`:
  `run.log`, `arguments.json`, `status.json`, `sample_index.json`, `report.txt`,
  and `results.csv` across all `256` clear quantized models (`128` shapes ×
  `5` and `8` bits).
