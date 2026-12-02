# CIC-IDS-2017 features for a benign-vs-anomaly forest

`CIC-IDS-2017/` holds the eight daily CICFlowMeter CSV exports
(`MachineLearningCVE/` or `TrafficLabelling/`): `2,830,743` raw data rows across
`79` columns in `MachineLearningCVE` (`78` flow features + `Label`, with
leading spaces on many headers) or `85` columns in `TrafficLabelling` (which
adds `Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Protocol`, and
`Timestamp`). All `14` attack classes are kept in scope (`2,273,097` benign,
`80.30%`; `557,646` attack, `19.70%`). Following `cicids2018-kdd-models/`,
the scripts stream CSVs in `200,000`-row chunks (`9` needed columns only),
clean encoding/header/numeric artifacts, and draw a deterministic
`2,000,000`-row stratified sample (`SEED = 0`, `--sample-rows 2000000`) to keep
RAM well under the `20 GiB` cap and keep Concrete ML calibration comparable to
`CSE-CIC-IDS-2018`.

The task is binary. Code `0` is `Benign` (`80.30%` of raw traffic). Codes
`1–14` are anomaly (`19.70%`). Keep all `15` family codes for stratified
sampling, stratified splitting, and per-family recall even though the forest
target is code `0` against codes `1–14`.

| Code | Canonical name | Raw CSV `Label` | Raw flows | Share of attacks |
|---:|---|---|---:|---:|
| 0 | `Benign` | `BENIGN` | 2,273,097 | — |
| 1 | `DoS_Hulk` | `DoS Hulk` | 231,073 | 41.44% |
| 2 | `PortScan` | `PortScan` | 158,930 | 28.50% |
| 3 | `DDoS` | `DDoS` | 128,027 | 22.96% |
| 4 | `DoS_GoldenEye` | `DoS GoldenEye` | 10,293 | 1.85% |
| 5 | `FTP_Patator` | `FTP-Patator` | 7,938 | 1.42% |
| 6 | `SSH_Patator` | `SSH-Patator` | 5,897 | 1.06% |
| 7 | `DoS_Slowloris` | `DoS slowloris` | 5,796 | 1.04% |
| 8 | `DoS_SlowHTTPTest` | `DoS Slowhttptest` | 5,499 | 0.99% |
| 9 | `Bot` | `Bot` | 1,966 | 0.35% |
| 10 | `WebAttack_BruteForce` | `Web Attack – Brute Force` | 1,507 | 0.27% |
| 11 | `WebAttack_XSS` | `Web Attack – XSS` | 652 | 0.12% |
| 12 | `Infiltration` | `Infiltration` | 36 | 0.01% |
| 13 | `WebAttack_SQL_Injection` | `Web Attack – Sql Injection` | 21 | 0.00% |
| 14 | `Heartbleed` | `Heartbleed` | 11 | 0.00% |

`DoS_Hulk`, `PortScan`, and `DDoS` account for `92.9%` of all attacks. A single
binary F1 follows those three high-volume classes, so every run records
per-family recall for all `14` attack families in CSV output and prints `Bot`,
`DoS_Slowloris`, `FTP_Patator`, `WebAttack_BruteForce`, `WebAttack_XSS`, and
`Infiltration` inline in `run.log` and `report.txt`.

Tree count, depth, and bit width follow the exact same two-stage protocol as
`cicids2018-kdd-models` and `kdd99-models`: plaintext forests sweep every tree
count in `2, 3, 4, 5` and every depth in `2, 3, 4, 5` (`16` shapes per feature
set, `128` forests across the `8` feature sets). Quantization is a second pass
on the validation winner of each feature set from `8` bits down to `5`.

## Experiment order

1. Stream every `*.csv` under `CIC-IDS-2017/` recursively in `200,000`-row
   chunks using `latin1` encoding (so CP1252 `0x96` bytes in
   `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` never trigger
   `UnicodeDecodeError`), reading only the seven candidate columns plus
   `Flow Duration` and `Label` (resolved via stripped, case-insensitive header
   matching with alias support for both `MachineLearningCVE` and
   `TrafficLabelling` / renamed CICFlowMeter mirrors).
2. Clean known CIC-IDS-2017 export artifacts before splitting:
   - Drop trailing blank rows (empty/`NaN` `Label` rows present in
     `TrafficLabelling`'s Thursday morning file) and repeated `"Label"` header
     rows.
   - Normalize raw labels by collapsing non-ASCII-alphanumeric characters to
     single spaces, so CP1252 `\x96`, UTF-8 `–`/`—`/`\ufffd`, mojibake, and
     hyphen variants of the three `Web Attack` labels map cleanly.
   - Coerce numeric fields with `pd.to_numeric(..., errors="coerce")` and drop
     rows containing `NaN` or `±inf` (`Flow Bytes/s` and `Flow Packets/s`
     divide by zero on `0`-duration flows).
   - Filter out CICFlowMeter integer-overflow / clock-skew negatives:
     `Flow Duration >= 0`, `Flow Bytes/s >= 0`, `Flow Packets/s >= 0`,
     `Total Length of Bwd Packets >= 0`, `Fwd IAT Min >= 0`, and
     `min_seg_size_forward >= 0` (critical in CIC-IDS-2017, where corrupted
     rows reach `-5.37×10^8` and would collapse `MinMaxScaler` at `5` bits).
   - Enforce bounded TCP/port ranges: `0 <= Destination Port <= 65535` and
     `-1 <= Init_Win_bytes_forward <= 65535` (`-1` marks non-TCP flows).
   - Store the cleaned stream as compact `float32` + `int8` arrays and draw a
     deterministic stratified sample of `2,000,000` rows at `SEED = 0`
     (`--sample-rows 2000000`; `<= 0` is refused). At `2,000,000` rows, even
     the smallest class (`Heartbleed`, `11` raw rows) retains `~8` rows across
     train/validation/test; a fallback stratification guard prevents crashes if
     a smaller `--sample-rows` is passed manually.
3. Split the sampled rows `60/20/20` (`1,200,000` / `400,000` / `400,000`),
   stratified on the `15` label codes at `SEED = 0`. Matching
   `cicunswnb15-models` and `cicids2018-kdd-models`, this is a row split so
   every attack family appears in train, validation, and test; flows from the
   same capture day and attack session sit on both sides, so these scores are
   an optimistic screen for apples-to-apples comparison of feature sets and FHE
   forest shapes across datasets.
4. Build the exact same eight feature matrices used in `cicids2018-kdd-models/`:
   the four-column behavioral core plus every subset of the three
   header/stack/port add-ons (`core`, each add-on alone, each pair, and all
   three). The add-ons are `min_seg_size_forward` (`segment`),
   `Init_Win_bytes_forward` (`window`), and `Destination Port` (`port`).
5. Transform every matrix the same way. Apply `log1p(clip(x, 0, None))` to
   `Flow Bytes/s`, `Total Length of Bwd Packets`, `Flow Packets/s`,
   `Fwd IAT Min`, and `Destination Port`. Leave `min_seg_size_forward` and
   `Init_Win_bytes_forward` unchanged. Fit `MinMaxScaler` on the `train` split
   of that matrix only, then clip `validation` and `test` to `[0, 1]`.
6. Fit a plaintext forest at each tree count in `2, 3, 4, 5` and each depth in
   `2, 3, 4, 5` (`class_weight="balanced"`, `max_features=1.0`, `SEED = 0`).
   Choose the winner per feature set on validation attack F1; ties go to lower
   benign false-positive rate, fewer trees, then shallower depth. Score each
   winner on `test` after that choice.
7. Refit each winner at `8, 7, 6, 5` bits in Concrete ML and predict in the
   clear (`fhe="disable"`). Choose a bit width from validation rows only.
   Record attack F1, precision, recall, benign false-positive rate, and all
   `14` per-family recalls. The script is `screen_feature_sets.py`.
8. Compile winners (or explicit sets) with `compile_screen_fhe.py`, verify
   clear reproduction against the screen report, score FHE simulation on test
   rows, and time `100` real encrypted records (`encrypt`, `server.run`,
   `decrypt`). `time_plaintext_models.py` times all `256` clear quantized
   models (`128` shapes × `5` and `8` bits) on the same `100` test records.
   The commands and pass rule are in `STATUS.md`.

## Feature-set design (aligned with `cicids2018-kdd-models/`)

Because the raw CIC-IDS-2017 CSVs reside on the dataset machine rather than in
this authoring workspace, the feature set directly mirrors the audited
CICFlowMeter schema from `cicids2018-kdd-models/FEATURES.md` (same UNB lab,
same CICFlowMeter-V3 extractor, same DoS/DDoS/Patator/Bot/WebAttack/Infiltration
taxonomy, plus `PortScan` and `Heartbleed`). Aligning all eight feature sets
enables direct cross-dataset comparison between CIC-IDS-2017 and
CSE-CIC-IDS-2018.

### Four behavioral core columns (`core`)

| Short name | CIC-IDS-2017 column | Transform | Physical axis & 5-bit rationale |
|---|---|---|---|
| `byts` | `Flow Bytes/s` | `log1p` | Payload throughput; `log1p` prevents heavy-tailed transfers from collapsing empty-payload floods/scans into 5-bit code `0`. |
| `bwd` | `Total Length of Bwd Packets` | `log1p` | Backward response volume; separates one-way floods and `PortScan` probes from bidirectional benign/HTTP sessions. |
| `pkts` | `Flow Packets/s` | `log1p` | Packet rate; allows depth `>= 3` trees to bracket benign traffic between fast floods/`PortScan`/`Patator` and slow `Slowloris`/`GoldenEye`/web attacks. |
| `iat` | `Fwd IAT Min` | `log1p` | Minimum forward inter-arrival time; captures scripted attack pacing independently of total byte volume. |

### Three header / stack / port add-ons (swept in all `7` non-empty subsets)

| Short name | CIC-IDS-2017 column | Transform | Fingerprint rationale & caveat |
|---|---|---|---|
| `segment` | `min_seg_size_forward` | `identity` | Minimum forward TCP header length (`20`, `32`, `40`, etc.); isolates OS/stack header fingerprints. Corrupted negative int32 overflow rows are dropped before scaling so linear bins stay intact. |
| `window` | `Init_Win_bytes_forward` | `identity` | Initial forward TCP window (`-1` on non-TCP, up to `65,535`); linear scaling preserves distinct attacker socket window constants that `log1p` would crush together at `5` bits. |
| `port` | `Destination Port` | `log1p` | Destination service port (`0..65,535`); `log1p` separates `21/22` (`Patator`), `53` (DNS), `80` (DoS/DDoS/Web), `443` (HTTPS), `8080` (`Bot`), and ephemeral `PortScan` ports into distinct 5-bit bins without a wide one-hot matrix. |

## Columns left out

| Columns | Reason |
|---|---|
| `Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Timestamp` | Session/host/time identifiers (only present in `TrafficLabelling/` exports). |
| `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate` | Eight constant-zero columns in CICFlowMeter exports. |
| `Fwd Header Length.1`, `Subflow Fwd Packets`, `Subflow Bwd Packets`, `Subflow Fwd Bytes`, `Subflow Bwd Bytes`, `Avg Fwd Segment Size`, `Avg Bwd Segment Size`, `Fwd PSH Flags`, `CWE Flag Count`, `ECE Flag Count` | Exact or near-exact CICFlowMeter duplicate columns (`Fwd Header Length` appears twice in raw CIC-IDS-2017 CSVs). |
| `FIN/SYN/RST/PSH/ACK/URG Flag Count`, `Fwd URG Flags`, `Active *`, `Idle *` | Sparse binary flags and burst timers (`> 95%` zero on most flags/timers) with weak single-cut separation at `5` bits. |
| `Flow Duration`, `Fwd Packets/s`, `Flow IAT Mean/Max`, `Fwd IAT Mean`, `Total Length of Fwd Packets`, `Fwd/Bwd Packet Length Max/Mean`, `Packet Length Mean/Std/Max`, `Average Packet Size` | Strongly collinear clusters represented by `Flow Bytes/s`, `Total Length of Bwd Packets`, `Flow Packets/s`, and `Fwd IAT Min`. |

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
