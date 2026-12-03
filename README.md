# TON_IoT – attack detection under missing sensor data

Step 1 of the study: **inventory** the TON_IoT dataset stored on Google Drive and
**audit** whether it is suitable for evaluating smart-home / IoT attack detection
when sensor data is missing.

## Run in Colab

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/<your-user>/toniot-missing-data.git
%cd toniot-missing-data
!pip install -q -r requirements.txt

DATA_ROOT = "/content/drive/MyDrive/TON_IoT"        # <- folder you uploaded
OUT_DIR   = "/content/drive/MyDrive/TON_IoT_audit"  # results are saved to Drive
!python scripts/run_audit.py --data-root "$DATA_ROOT" --out-dir "$OUT_DIR"
```

Or open `notebooks/01_inventory_audit.ipynb`.

Options: `--inventory-only`, `--no-train-test`, `--no-plots`,
`--max-rows-probe 200000`, `--min-samples-per-attack 500`,
`--count-rows-max-mb 0` (row-count every CSV; set e.g. 500 to skip huge network files).

> If your Drive copy holds `.zip`/`.rar` files, the inventory flags them. Extract them first
> (e.g. `!unzip -q file.zip -d /content/drive/MyDrive/TON_IoT/`).

## What it does

**Inventory** (`inventory_files.csv`, `inventory_summary.csv`): every file with
category (IoT processed / IoT train-test / network / Linux / Windows / pcap / archive / docs),
device, size, row count, and header.

**Audit** (per IoT telemetry file, for both `Processed_IoT_dataset` and `Train_Test_IoT_dataset`):

| Block | What is measured | Why it matters for the study |
|---|---|---|
| Column quality | empty cells, padded whitespace, raw vs clean cardinality, unparseable numbers, ranges | natural missingness and encoding quirks (e.g. `true/false` mixed with `1/0`) |
| Labels | `type`/`label` counts, consistency | class balance, enough samples per attack |
| Time | parse rate, sorting, sampling interval, duplicate timestamps, natural gaps | missingness already present; resampling choices |
| Segments & temporal mixing | contiguous runs of each attack; how much normal data falls in each attack window | time-leakage risk, split design |
| Duplicates | exact duplicates, same features with different labels | label noise / ambiguity |
| Separability probes | decision-tree macro-F1 with values only, time only, values+time, chronological split | is there sensor signal to lose? is time leaking the label? |
| Sensor ablation | macro-F1 when each sensor is dropped | preview of per-sensor missingness sensitivity |
| Cross-device alignment | shared seconds between devices, label agreement | feasibility of a merged multi-sensor view |
| Processed vs Train_Test | row overlap, class distribution shift | which version to use |

**Suitability checks C1–C11** → `suitability_checks.csv` with PASS / WARN / FAIL and evidence.

Main output: `AUDIT_REPORT.md` (plus `audit_full.json`, per-device CSVs and PNG plots).

## Network-flow audit (`--part network`)

The missing-data study runs on TON_IoT **network flows** (`Processed_Network_dataset`, 23 CSVs, ~22M Zeek flows,
plus `train_test_network.csv`). The IoT telemetry audit showed that its labels follow attack time windows, while its
sensor values carry almost no attack signal.

```python
!python scripts/run_audit.py --data-root "$DATA_ROOT" --out-dir "$OUT_DIR" --part network --net-max-files 2   # quick test
!python scripts/run_audit.py --data-root "$DATA_ROOT" --out-dir "$OUT_DIR" --part network                     # full
```

One streaming pass (500k-row chunks, memory-safe) + probes on a uniform per-class sample (`--net-sample-per-class 20000`).
Outputs in `OUT_DIR/network/{processed,train_test}/`:

| File | Content |
|---|---|
| `NETWORK_REPORT.md`, `network_checks.csv` | checks N1–N11 (schema, labels, class sizes, signal, ID/time leakage, chronological generalisation, conflicts, group-loss sensitivity, multi-day classes, source-IP leakage) |
| `class_time_windows.csv`, `class_by_day.csv/.png` | when each class occurs |
| `column_missingness.csv`, `group_presence_pct_by_class.csv/.png` | Zeek `-` **structural** missingness by column, group and class |
| `group_ablation.csv` | macro-F1 when conn / dns / ssl / http / weird groups are removed = preview of missing-data impact |
| `feature_importance_behaviour.csv` | most used behavioural features |
| `src_ip_purity.csv`, `dst_ip_purity.csv` | IP-based leakage |
| `network_summary.json` | duplicates, probes, train_test overlap with processed |

Feature groups: `id` (IPs, ports), `time` (ts), `conn` (proto, service, bytes, packets, state…), `dns_*`, `ssl_*`, `http_*`, `weird_*`.

## Step 2: dataset builder + missing-data experiments (`notebooks/02_build_dataset_and_experiments.ipynb`)

### Build the study dataset
```bash
python scripts/build_dataset.py --data-root "$DATA_ROOT" --out "$STUDY/toniot_nf_cap50k.parquet" --cap 50000
```
- Reads all `Network_dataset_*.csv` in one chunked pass.
- **Features (32):** conn (8 numeric + proto/service/conn_state), dns, ssl, http and weird fields.
  **Excluded (leakage):** ts, src/dst IP, src/dst port, uid, http_referrer. ts is kept only to build splits and burst outages.
  Free-text fields (dns_query, http_uri, ssl_subject…) are only added with `--include-text`.
- **Structural absence** (Zeek `-`) is encoded as `-1` (numeric) or `"-"` (categorical). **Injected missingness is always NaN**, so the two never mix.
- **Deduplication:** distinct (features + class) vectors only, chosen as a uniform random sample per class (bottom-k hashing), capped at `--cap` per class. Each vector keeps its earliest ts.
- **Conflicts** (the same vector in several classes): `--conflict-policy keep|drop|majority`, default `keep`. Statistics are in `.meta.json`.
- **Splits:** `split_chrono` (per class: earliest 70% train, next 15% val, latest 15% test; this is the main split) and `split_random` (stratified).

### Run experiments
```bash
python scripts/run_experiments.py --dataset "$STUDY/toniot_nf_cap50k.parquet" --out-dir "$STUDY/exp_quick" --preset quick
```
| | |
|---|---|
| Scenarios | `mcar`, `mcar:<group>` (only that group's features), `mnar` (large conn counters more likely missing), `group:<conn,dns,ssl,http,weird>` (log record lost), `burst[:group]` (time-contiguous outage), `feature:<name>` (one feature; rate 1.0 = lost) |
| Strategies | `mean`, `median`, `hotdeck`, `indicator`, `knn` (`knn_<N>` = N reference rows), `locf`, `native` (HGB; DT/RF with sklearn ≥ 1.4), `drop_retrain`; strong imputers `mice` (IterativeImputer + BayesianRidge), `missforest` (IterativeImputer + extra-trees), `dae` (denoising autoencoder, PyTorch) |
| Models | `dt`, `rf`, `hgb` (scikit-learn, CPU), `xgb`, `mlp` (GPU when available); class_weight=balanced by default |
| Inject | `test` (clean training, missing at deployment; cached models), `both` (same rate in train + test), `train@<r>` (train at a fixed rate r, test at every rate), `train@<r>/rows<f>` (only a fraction f of training rows get missing cells), `train@<r>[/rows<f>]/<scenario>` (training missingness from another scenario, e.g. `train@0.3/rows0.5/mcar`) |
| Presets | `quick`, `main`, `train_missing`, `sens_conn_mcar`, `sens_knn_ref`, `sens_mismatch`, `main_gpu`, `strong_quick`, `strong`, `strong_train30`, `select` (masked validation on the val split), `strong_train30_rows`, `adv_quick`, `adv`, `adv_defence` (attacker-induced missingness); every list can be overridden (`--models hgb --seeds 0 1 ...`) |

Attacker-induced missingness (WP6): scenarios `adv:<target>[+bg<b>]` — rate is the attacker budget (fraction of
attack flows whose logged features are suppressed; normal flows untouched); target `top1|top3|top5` (audit key
features), a group name (`@primary`), `all`, or `rand30`; `+bg0.1` makes the same features fail in 10% of all flows.
Extra columns: `adv_n_manipulated`, `adv_evasion_pct` (manipulated attack flows predicted normal), `adv_correct_pct`,
`alarm_attack_recall` / `alarm_normal_fpr` (model OR "flag any flow with a missing cell").

Imputer selection: `scripts/selection_report.py --val-dir <select run> --test-dir <strong run>` picks the imputer from
validation results only and scores the pick on the test results (regret vs the best imputer, gain vs always-KNN).
`results.csv` also records the imputation error on the masked cells (`imp_nrmse`: signed-log RMSE scaled by the
training std; `imp_cat_acc`: categorical cells restored exactly).

Outputs: `results.csv` (one row per run; resumable), `summary.csv`, `ranking.csv`, `ranking_overall.csv`,
`curves_*.png`, `diagnostics.json`, `EXPERIMENT_REPORT.md`.

> **LOCF caveat.** In TON_IoT every attack occupies its own time window, so the previous flow is almost always the same class (`diagnostics.json`).
> LOCF can therefore carry class information forward. Always read it against `hotdeck` and the random split.

## GPU (CUDA)

| Component | Runs on | Notes |
|---|---|---|
| KNN imputation (`knn`, `knn_<N>`) | **GPU** (PyTorch) when CUDA is available, else scikit-learn | `--knn-backend auto|torch|sklearn`; identical results to scikit-learn with a complete reference set (float32 rounding otherwise) |
| `dae` imputation | **GPU** (PyTorch) when CUDA is available | 3 hidden layers of 256; trained to reconstruct randomly hidden cells (hiding rate per row ~ U(0, 0.8)) |
| `mice`, `missforest` imputation | CPU | scikit-learn IterativeImputer, fit on 20k training rows (`--strong-fit-rows`) |
| `xgb` model | **GPU** (`device="cuda"`) | XGBoost hist trees; handles NaN natively → `native` strategy |
| `mlp` model | **GPU** (PyTorch) | 2 hidden layers (256, 128), balanced class weights, early stopping |
| `dt`, `rf`, `hgb` | CPU | scikit-learn has no CUDA support; kept for comparability with finished runs |

`--device auto` (default) uses CUDA when a GPU runtime is attached; `--device cuda` fails loudly if none is.
Presets `quick_gpu` / `main_gpu` run the grids with `xgb` + `mlp`. The device used is recorded in `diagnostics.json`.

## Multiple datasets (`--dataset`)

| Dataset | `--dataset` | Files expected under `--data-root` | Notes |
|---|---|---|---|
| TON_IoT network flows | `toniot` (default) | `Network_dataset_*.csv` | Zeek; groups conn / dns / ssl / http / weird |
| CIC IoT-DIAD 2024 (AD flow features) | `cic_diad` (8 categories) / `cic_diad_subtype` | `<category>/[<subtype>/]*.pcap_Flow.csv` | CICFlowMeter, 84 columns; class from the folder (Label = NeedManualLabel); `Infinity`/`NaN` rates → structural; groups volume / pktlen / rate / iat / flags; **initwin** flagged. Run `scripts/diad_label_check.py` first (background traffic in attack captures) |
| UNSW-NB15 | `unsw_nb15` | `UNSW-NB15_1.csv` … `_4.csv` (+ `NUSW-NB15_features.csv`) | Argus + Bro, no header, 49 columns; groups basic / content / timing / app; **ttl** and **context** (`ct_*`) groups kept out of the model by default (suspected shortcuts; `--include-groups ttl context` to override) |

The builder now runs a **leakage / signal audit** on the de-duplicated sample (`<out>.audit.md`): identifier-only,
time-only, each group alone, flagged groups, group removal, per-class chronological generalisation. It chooses the
`@primary` / `@second` groups and the `@k1..@k5` key features used by the scenario presets
(e.g. `group:@primary`, `feature:@k1`), so every preset runs unchanged on every dataset.

## Test without the real data

```bash
python tools/make_mock_toniot.py /tmp/mock_toniot --network
python tools/make_mock_toniot.py /tmp/mock_unsw --unsw   # UNSW-NB15-shaped files
python scripts/build_dataset.py --data-root /tmp/mock_toniot --out /tmp/study/nf.parquet --cap 5000
python scripts/run_experiments.py --dataset /tmp/study/nf.parquet --out-dir /tmp/study/exp --preset quick
python scripts/run_audit.py --data-root /tmp/mock_toniot --out-dir /tmp/audit_out
```

## Layout

```
src/toniot_study/   config, inventory, loaders, audit, report, pipeline
scripts/run_audit.py
notebooks/01_inventory_audit.ipynb
tools/make_mock_toniot.py
```

## Paper figures, tables and statistics (WP7)
`python scripts/paper_figures.py --outputs <outputs root> --out paper/` regenerates every figure (fig1–fig7), table
(table1–table10) and statistical test from the experiment outputs. See `REPRODUCE.md` for the full pipeline, from the
raw datasets to the paper, and `scripts/env_report.py` to record the software versions.
