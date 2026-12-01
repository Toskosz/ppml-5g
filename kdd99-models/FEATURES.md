# NSL-KDD (KDD Cup 1999) features for a benign-vs-anomaly forest

The repository root holds the original NSL-KDD split from `main`: `Train.txt`
(`125,973` rows, `KDDTrain+`) and `Test.txt` (`22,544` rows, `KDDTest+`),
totaling `148,517` connection records across `43` headerless CSV columns (`41`
KDD features, `label`, and the NSL-KDD `difficulty_level` metadata column).
`difficulty_level` is a post-hoc benchmark score (how many of 21 reference
classifiers classified the row correctly) and is strictly dropped on load.

The task is binary. Code `0` is `Benign` (`normal`, `53.46%` of `Train.txt`,
`43.08%` of `Test.txt`). Codes `1–4` are anomaly (`46.54%` of `Train.txt`,
`56.92%` of `Test.txt`), grouped into the four standard KDD attack families:
`DoS`, `Probe`, `R2L`, and `U2R`. Keep all five family codes for stratified
`train`/`validation` splitting and per-family recall even though the forest
target is code `0` against codes `1–4`.

| Code | Canonical name | Raw labels in `Train.txt` / `Test.txt` | `Train.txt` rows | `Test.txt` rows | Share of `Train.txt` attacks | Share of `Test.txt` attacks |
|---:|---|---|---:|---:|---:|---:|
| 0 | `Benign` | `normal` | 67,343 | 9,711 | — | — |
| 1 | `DoS` | `back`, `land`, `neptune`, `pod`, `smurf`, `teardrop`, `apache2`, `mailbomb`, `processtable`, `udpstorm`, `worm` | 45,927 | 7,460 | 78.33% | 58.13% |
| 2 | `Probe` | `ipsweep`, `nmap`, `portsweep`, `satan`, `mscan`, `saint` | 11,656 | 2,421 | 19.88% | 18.87% |
| 3 | `R2L` | `ftp_write`, `guess_passwd`, `imap`, `multihop`, `phf`, `spy`, `warezclient`, `warezmaster`, `httptunnel`, `named`, `sendmail`, `snmpgetattack`, `snmpguess`, `xlock`, `xsnoop` | 995 | 2,885 | 1.70% | 22.48% |
| 4 | `U2R` | `buffer_overflow`, `loadmodule`, `perl`, `rootkit`, `ps`, `sqlattack`, `xterm` | 52 | 67 | 0.09% | 0.52% |

`DoS` accounts for `78.33%` of attacks in `Train.txt` (`58.13%` in `Test.txt`),
while `Test.txt` introduces `17` novel attack subtypes (`3,750` rows, `16.6%` of
`Test.txt`) that never appear in `Train.txt` and raises `R2L` from `0.79%` to
`12.80%` of all rows. Unlike the row-random optimistic screens on
`CIC-UNSW-NB15` and `CSE-CIC-IDS-2018`, keeping the official `Test.txt` as the
held-out test split evaluates genuine generalization to unseen attack variants.
Every run records per-family recall for all `4` attack families (`DoS`, `Probe`,
`R2L`, `U2R`) in CSV outputs, `run.log`, and `report.txt`.

Tree count, depth, and bit width follow the same two-stage protocol as
`cicids2018-kdd-models`: plaintext forests sweep every tree count in
`2, 3, 4, 5` and every depth in `2, 3, 4, 5` (`16` shapes per feature set,
`128` forests across the `8` feature sets). Quantization is a second pass on
the validation winner of each feature set from `8` bits down to `5`.

## Experiment order

1. Read `../Train.txt` (`125,973` rows) and `../Test.txt` (`22,544` rows) with
   the 43-column KDD header schema, drop `difficulty_level`, verify every raw
   label maps to one of the `5` canonical family codes (`0..4`), coerce the
   seven candidate numeric columns, and verify all values are finite and
   non-negative. No subsampling is needed (`148,517` rows fit comfortably in
   RAM).
2. Drop columns that are post-hoc metadata, constants, high-cardinality
   categoricals, or near-zero content counters before splitting:
   - Post-hoc benchmark metadata: `difficulty_level`.
   - Identical-zero constant column: `num_outbound_cmds` (`100%` zero).
   - High-cardinality / discrete categorical strings that require wide one-hot
     matrices (`protocol_type`, `service`, `flag` — `70` unique services, `11`
     flags) and smear shallow axis-aligned trees.
   - Near-zero host/content flags (`97.9%–100%` zero, binary AUC `0.500–0.509`):
     `land`, `wrong_fragment`, `urgent`, `hot`, `num_failed_logins`,
     `num_compromised`, `root_shell`, `su_attempted`, `num_root`,
     `num_file_creations`, `num_shells`, `num_access_files`, `is_host_login`,
     `is_guest_login`.
3. Split `Train.txt` `75/25` (`94,479` train / `31,494` validation), stratified
   on the `5` family codes at `SEED = 0`, and hold `Test.txt` (`22,544` rows)
   strictly untouched as `test`. Validation chooses tree count, depth, and bit
   width; `Test.txt` is scored only after selection.
4. Build eight feature matrices: the four-column behavioral core plus every
   subset of the three host-history / session-state add-ons (`core`, each
   add-on alone, each pair, and all three). The add-ons are
   `dst_host_srv_count` (`host`), `dst_host_same_src_port_rate` (`srcport`),
   and `logged_in` (`login`).
5. Transform every matrix the same way. Apply `log1p(clip(x, 0, None))` to
   `src_bytes`, `dst_bytes`, and `count`. Leave `same_srv_rate`,
   `dst_host_srv_count`, `dst_host_same_src_port_rate`, and `logged_in`
   unchanged. Fit `MinMaxScaler` on the `train` split of that matrix only, then
   clip `validation` and `test` to `[0, 1]`.
6. Fit a plaintext forest at each tree count in `2, 3, 4, 5` and each depth in
   `2, 3, 4, 5` (`class_weight="balanced"`, `max_features=1.0`, `SEED = 0`).
   Choose the winner per feature set on validation attack F1; ties go to lower
   benign false-positive rate, fewer trees, then shallower depth. Score each
   winner on `test` after that choice.
7. Refit each winner at `8, 7, 6, 5` bits in Concrete ML and predict in the
   clear (`fhe="disable"`). Choose a bit width from validation rows only.
   Record attack F1, precision, recall, benign false-positive rate, and all
   `4` per-family recalls. The script is `screen_feature_sets.py`.
8. Compile winners (or explicit sets) with `compile_screen_fhe.py`, verify
   clear reproduction against the screen report, score FHE simulation on
   `Test.txt`, and time `100` real encrypted records (`encrypt`, `server.run`,
   `decrypt`). `time_plaintext_models.py` times all `256` clear quantized
   models (`128` shapes × `5` and `8` bits) on the same `100` test records.
   The commands and pass rule are in `STATUS.md`.

## How a column earned a place

1. **Single-feature and multi-cut separation across all 4 attack families.**
   Mann–Whitney AUC (folded to `[0.5, 1.0]`) and 5-bit 1-cut stress checks
   were measured on all `125,973` rows of `Train.txt` (`46.54%` attack
   prevalence; always-attack F1 `0.635`). Volume (`src_bytes`, `dst_bytes`)
   separates `DoS` and `Probe` cleanly (`AUC 0.90–0.95`), while 2-second
   connection count (`count`) and 100-connection destination-host history
   (`dst_host_srv_count`, `dst_host_same_src_port_rate`) carry strong signal
   for `R2L` (`AUC 0.72–0.86`) and `U2R` (`AUC 0.76–0.95`).
2. **Low-bit survival after cheap monotone compression.** On `Train.txt`,
   `src_bytes` reaches `1.38×10^9` and `dst_bytes` reaches `1.31×10^9`. Raw
   `MinMaxScaler` (used in the legacy `main` branch `model.py`) collapses
   nearly every flow into 5-bit code `0`, pinning single-cut 5-bit F1 at the
   `0.635` always-attack floor. Applying `log1p` before `MinMaxScaler` lifts
   single-cut 5-bit F1 from `0.635` to `0.908` (`src_bytes`) and `0.901`
   (`dst_bytes`).
3. **Low redundancy inside the core.** Pairwise Spearman `|r|` (measured on
   `5,000` benign + `5,000` attack rows from `Train.txt`) stays between `0.46`
   and `0.76` across the four core columns, avoiding the `|r| >= 0.91`
   redundant pairs (`same_srv_rate` vs `diff_srv_rate` `-0.91`;
   `serror_rate` vs `dst_host_serror_rate` `+0.94`; `dst_host_srv_count` vs
   `dst_host_same_srv_rate` `+0.92`).
4. **Explicit isolation of stateful host-history and content-inspection
   add-ons.** `CORE` uses only per-connection byte volumes and 2-second flow
   counters (`src_bytes`, `dst_bytes`, `count`, `same_srv_rate`). The three
   add-ons isolate features that require extra state or deep packet
   inspection: 100-connection destination-host tables (`dst_host_srv_count`,
   `dst_host_same_src_port_rate`) and application-layer login tracking
   (`logged_in`).

## Hypothesis: four behavioral core columns

Numbers below are from all `125,973` rows of `Train.txt` (`46.54%` attack
prevalence; always-attack F1 `0.635`).

| Column | Transform | Benign median | Attack median | Binary AUC | 5-bit 1-cut F1 | Benign FPR |
|---|---|---:|---:|---:|---:|---:|
| `src_bytes` | `log1p` | 233 | 0 | 0.899 | 0.908 | 6.9% |
| `dst_bytes` | `log1p` | 379 | 0 | 0.900 | 0.901 | 16.3% |
| `count` | `log1p` | 4 | 138 | 0.821 | 0.801 | 12.1% |
| `same_srv_rate` | `identity` | 1.00 | 0.08 | 0.874 | 0.844 | 4.8% |

In a 5-bit single-tree CART prototype on these four columns alone, validation
F1 reaches `0.908` at depth `2` (`Test.txt` F1 `0.747`, benign FPR `3.5%`) and
`0.961` at depth `5` (`Test.txt` F1 `0.752`, benign FPR `2.2%`), clearing the
`0.70` F1 gate even at depth `2` on the unseen-attack `Test.txt` split.

### `src_bytes`, with `log1p`

Source-to-destination payload bytes (`0` to `1.38×10^9`; binary AUC `0.899`)
is the single strongest KDD feature once tail-compressed. Benign connections
transfer a median of `233` bytes, whereas SYN floods and port scans carry `0`
bytes (`DoS` AUC `0.901`, `Probe` AUC `0.949`, `R2L` AUC `0.766`). Raw
`MinMaxScaler` collapses 5-bit 1-cut F1 to `0.635`; `log1p` lifts it to
`0.908` (`recall 0.898`, benign FPR `6.9%`).

### `dst_bytes`, with `log1p`

Destination-to-source payload bytes (`0` to `1.31×10^9`; binary AUC `0.900`)
captures server response volume (`379` benign median vs `0` attack median;
`DoS` AUC `0.901`, `Probe` AUC `0.915`, `U2R` AUC `0.748`). After `log1p`, a
single 5-bit cut achieves F1 `0.901` (`recall 0.973`, benign FPR `16.3%`).
Spearman correlation with `src_bytes` is `+0.71`.

### `count`, with `log1p`

Number of connections to the same destination host in the past two seconds
(`0..511`; binary AUC `0.821`, `4` benign median vs `138` attack median).
`count` is the primary volumetric-rate axis (`DoS` AUC `0.932`, `R2L` AUC
`0.786`, `U2R` AUC `0.762`). `log1p` resolves the low-count normal regime
(`1..10`) cleanly at `5` bits (1-cut F1 `0.801`, benign FPR `12.1%`).
Spearman correlation is `-0.54` with `src_bytes` and `-0.46` with `dst_bytes`.

### `same_srv_rate`, unchanged

Fraction of connections in the 2-second window targeting the same service
(`[0, 1]`; binary AUC `0.874`, `1.00` benign median vs `0.08` attack median).
Multi-port floods and horizontal scans spread across services, giving a
single 5-bit cut F1 `0.844` at benign FPR `4.8%` (`DoS` AUC `0.938`, `Probe`
AUC `0.657`). Represents the `{same_srv_rate, diff_srv_rate}` cluster
(`|r| = 0.91`) with higher AUC and cleaner linear spacing at `5` bits.

## Hypothesis: the three add-ons, in every subset

### `dst_host_srv_count`, unchanged (`host`)

Count of connections in the last `100` to the same destination host and
service (`0..255`; binary AUC `0.892`, `255` benign median vs `12` attack
median). Linear `identity` scaling maps `8` counts per 5-bit bin (1-cut F1
`0.847`, benign FPR `18.5%`) and delivers strong recall across every family,
especially minority classes (`DoS` `0.893`, `Probe` `0.891`, `R2L` `0.864`,
`U2R` `0.948`). Kept as an add-on because maintaining a 100-connection
per-host sliding table is stateful.

### `dst_host_same_src_port_rate`, unchanged (`srcport`)

Fraction of the last `100` connections to the destination host sharing the
current source port (`[0, 1]`; binary AUC `0.630`). Like `Flow Pkts/s` in
`CSE-CIC-IDS-2018`, its binary AUC understates its value because family
distributions separate cleanly (`DoS` `0.745`, `Probe` `0.793`, `R2L`
`0.717`, `U2R` `0.787`) and it is nearly orthogonal to `dst_bytes` (`+0.10`)
and `dst_host_srv_count` (`+0.19`). Adding `srcport` to `core` lifts 5-bit
depth-4 CART `Test.txt` F1 from `0.757` to `0.771`.

### `logged_in`, unchanged (`login`)

Binary indicator (`{0, 1}`; binary AUC `0.838`, `1` benign median vs `0`
attack median; 5-bit 1-cut F1 `0.841`, benign FPR `28.9%`) recording whether
an application login succeeded. It is a KDD content feature requiring
payload/session inspection rather than L3/L4 flow headers, so isolating it as
an add-on measures how much shallow-tree accuracy depends on application-layer
state.

## Columns left out

| Columns | Reason |
|---|---|
| `difficulty_level` | Post-hoc NSL-KDD benchmark metadata (classifier agreement count); using it leaks label difficulty. |
| `num_outbound_cmds` | Identically `0` on every row in `Train.txt` and `Test.txt`. |
| `protocol_type`, `service`, `flag` | Categorical strings (`3`, `70`, `11` unique values); one-hot encoding inflates feature count and `flag == SF` is already collinear with `src_bytes` (`\|r\| = 0.87`) and `same_srv_rate` (`\|r\| = 0.81`). |
| `land`, `wrong_fragment`, `urgent`, `hot`, `num_failed_logins`, `num_compromised`, `root_shell`, `su_attempted`, `num_root`, `num_file_creations`, `num_shells`, `num_access_files`, `is_host_login`, `is_guest_login` | `97.9%–100%` zero, both class medians `0`, binary AUC `0.500–0.509`. |
| `duration` | `92.0%` zero, both medians `0`, binary AUC `0.541`. |
| `diff_srv_rate`, `serror_rate`, `srv_serror_rate`, `dst_host_serror_rate`, `dst_host_srv_serror_rate` | Strongly collinear with `same_srv_rate` (`\|r\| = 0.75–0.91`) and each other (`\|r\| = 0.94`). |
| `dst_host_same_srv_rate`, `dst_host_diff_srv_rate`, `dst_host_count` | Strongly collinear with `dst_host_srv_count` (`\|r\| = 0.83–0.92`). |
| `rerror_rate`, `srv_rerror_rate`, `dst_host_rerror_rate`, `dst_host_srv_rerror_rate`, `srv_count`, `srv_diff_host_rate`, `dst_host_srv_diff_host_rate` | Lower binary AUC (`0.559–0.682`) and `69%–87%` zero on error-rate columns. |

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
