
# TRACE and Window Transformers for Customer Journey Forecasting on Criteo

DATA612 Group 3 final project.

**Group members:** Shashank Ashoka, Rachel Huang, Abhyudaya Lohani

## Project objective

Given a customer's history of advertising touchpoints, predict:

1. whether the customer will convert in the next 12-hour window (primary task); and
2. which campaigns the customer will see in that window.

We compare **TRACE**, an event-level relational Transformer, with strong non-sequential, recurrent and
window-based Transformer baselines on the public Criteo Attribution Modeling for Bidding dataset.
The final report also covers multi-touch attribution (Criteo, Taobao), transfer to Lu & Kannan's
journey data, and multi-behavior sequential recommendation (Retailrocket, Taobao).

## What is in this repository

- **Data pipeline:** 12-hour (and 6-hour) windows, labels, chronological and user-disjoint splits, leakage tests.
- **Window-model study:** Lu & Kannan (adapted), iTransformer, PatchTST and LSTM, plus window-feature
  GBDT and logistic regression, each with 3 seeds and user-bootstrap confidence intervals.
- **Ablations:** attention-head count, customer-specific head weights, 6-hour vs. 12-hour windows.
- **Benchmarks:** the same window models on Retailrocket.
- **Marketing-mix extension:** DeepCausalMMM on PySiMMMulator synthetic data (`notebooks/MMM_PySiMMMulator.ipynb`).
- - **TRACE:** code in [`TRACE/`](TRACE/README.md): experiment scripts, a reproduction runner and recorded reference metrics for attribution, transfer, MBSR and parameter-matched controls. The forecasting model code is included ([`TRACE/scripts/A09_A11_TRACE_Forecasting.py`](TRACE/scripts/A09_A11_TRACE_Forecasting.py)), but the original training run, LightGBM fusion and trained checkpoint behind the reported 12-hour results are not yet uploaded. [`STAJT/`](STAJT/README.md) holds Shashank's earlier event-level model.

## Main results (12-hour conversion, chronological test: 20,121,228 windows, 0.188% positive)

| Model | PR-AUC (chronological) | PR-AUC (unseen users) | ROC-AUC | Top-10% capture |
|---|---|---|---|---|
| TRACE + LightGBM (1 run, TRACE pipeline) | **0.0315** | not run | 0.8905 | 66.1% |
| TRACE, multi-task (1 run, TRACE pipeline) | 0.0301 | not run | 0.8884 | 65.5% |
| iTransformer (3 seeds) | 0.0291 ± 0.0009 | 0.0299 ± 0.0006 | 0.8638 | 59.0% |
| LSTM (3 seeds) | 0.0267 ± 0.0002 | 0.0262 ± 0.0009 | 0.8491 | 55.1% |
| GBDT, window features (3 seeds) | 0.0259 ± 0.0004 | 0.0262 ± 0.0002 | 0.8491 | 54.8% |
| PatchTST (3 seeds) | 0.0255 ± 0.0007 | 0.0258 ± 0.0006 | 0.8476 | 54.7% |
| Lu & Kannan, adapted (3 seeds) | 0.0254 ± 0.0006 | 0.0269 ± 0.0011 | 0.8640 | 58.8% |
| Logistic, window features (1 seed) | 0.0192 | 0.0194 | 0.8203 | 48.7% |

± is the seed standard deviation; window-model ROC-AUC and capture are chronological-test means over
the seeds. A random ranking scores PR-AUC ≈ 0.0019. The strongest retrained baseline in TRACE's
pipeline, LightGBM, scores 0.0290. TRACE rows come from the TRACE pipeline; see
[`TRACE/README.md`](TRACE/README.md) for what can currently be re-run. Full tables and the other
tasks are in the final report and in `results/tables/`.

Key findings from this repository's window-model study:
- 6-hour and 12-hour windows give the same PR-AUC (−0.0005 [−0.0011, +0.0001]).
- Uniform head weights beat Lu & Kannan's customer-specific weights (0.0275 vs. 0.0247, seed 1).
- Campaign prediction is dominated by retargeting: ranking a user's past campaigns reaches Recall@10 0.886.

## Reproducing the results

[`docs/reproduce.md`](docs/reproduce.md) lists the exact command behind every window-model and
baseline row of `results/tables/results.csv`, from the raw data to the confidence intervals, plus a
5-minute check of the whole pipeline on a 2% user sample:

```bash
python scripts/prepare_criteo.py --all-windows                     # data -> data/processed/
python scripts/run_baselines.py --data-dir data/processed/criteo_w12h --neg-rate 0.01 \
    --skip-campaign --save-predictions results/predictions          # logistic, GBDT, recency
python scripts/train_transformer.py --model lu_kannan --data-dir data/processed/criteo_w12h \
    --seed 1 --save-predictions results/predictions                 # also itransformer, patchtst, lstm
python scripts/train_window_baselines.py --model gbdt --data-dir data/processed/criteo_w12h \
    --seed 1 --save-predictions results/predictions                 # window-feature GBDT / logistic
python scripts/evaluate_predictions.py --split chrono_test         # CIs, subgroups, results.csv (and user_test)
```

For TRACE experiments, see [`TRACE/README.md`](TRACE/README.md).

## Primary dataset

**Criteo Attribution Modeling for Bidding**
Measured on the full file (`criteo_attribution_dataset.tsv.gz`):
- 30.92 days of advertising traffic (62 twelve-hour / 124 six-hour windows)
- 16,468,027 impressions from 6,142,256 users
- 438,730 distinct conversions (by user + `conversion_id`; 236,331 attributed to Criteo)
- 675 anonymized campaigns

Note: the dataset page quotes ~45K conversions and ~700 campaigns; the counts above are what
the file actually contains. See `docs/design_notes.md` §1 for the full-data statistics.

The raw dataset is **not** committed to GitHub. Download it separately into `data/raw/`.

## Data pipeline

```text
Raw Criteo logs
      |
      v
sort by user + timestamp
      |
      v
aggregate into 12-hour windows (and 6-hour for the ablation)
      |
      v
campaign features + next-window conversion and campaign labels
      |
      v
chronological train/validation/test split
      |
      +--> user-disjoint evaluation
```

### Running it

```bash
bash scripts/download_criteo.sh                 # -> data/raw/
python scripts/prepare_criteo.py --check-only   # verify columns/separator/timestamp unit
python scripts/prepare_criteo.py --all-windows  # -> data/processed/criteo_w12h/, criteo_w6h/
pytest                                          # window, label and split-leakage tests
```

See [`docs/design_notes.md`](docs/design_notes.md) for table definitions, leakage rules and split boundaries.

## Evaluation

- **Conversion:** PR-AUC (primary), ROC-AUC, top-10% capture and lift, ECE and Brier score,
  with 95% user-bootstrap confidence intervals and subgroup results.
- **Campaigns:** Recall@10, Precision@10, NDCG@10, MAP@10 and Recall@10 on new-to-user campaigns.

## Repository structure

```text
.
├── configs/              # experiment configuration files
├── data/                 # raw/, interim/, processed/ (all gitignored)
├── docs/                 # reproduce.md, design notes, protocols, references
├── notebooks/
│   ├── colab/            # Colab training and benchmark data-prep notebooks
│   └── MMM_PySiMMMulator.ipynb
├── results/
│   ├── figures/
│   └── tables/           # results.csv, CIs, ablations, benchmarks
├── scripts/              # entry points (data, training, evaluation, Zaratan jobs)
├── src/                  # data, models, training, evaluation
├── TRACE/                # TRACE experiment scripts, runner, reference metrics
├── STAJT/                # Shashank's earlier event-level model
├── tests/
├── CONTRIBUTING.md
├── environment.yml
└── README.md
```

## Contributions

- **Shashank Ashoka** led the design and implementation of TRACE, including context-conditioned
  relational attention, adaptive representation fusion, and task-specific expert routing. He developed
  the event-level forecasting, multi-touch attribution, and multi-behavior sequential recommendation
  pipelines; conducted the baseline benchmarking, architectural ablations, JEPA-inspired pretraining,
  cross-domain transfer, and LoRA experiments; designed the architectural illustrations and the
  interactive demo; and contributed to the formulations, analysis, report, and presentation.
- **Rachel Huang** acquired and validated the data, built the windowing, labels, and splits, produced
  the dataset statistics and figures, implemented the conversion and campaign baselines and the data
  loader, added the ranking, lift, calibration, and validation-tuned F1 metrics, set up the Zaratan
  environment, wrote the 38 tests, built the bootstrap CI and subgroup evaluation, LSTM and Lu and
  Kannan runs, ran the window-length ablation, and integrated the team's results into the presentation
  and report.
- **Abhyudaya Lohani** led the shared repository and its documentation, wrote the reproducibility guide,
  and implemented the seeded training scripts for the window models (Lu and Kannan, iTransformer,
  PatchTST, and LSTM) and the window-feature GBDT and logistic regression baselines. He trained the
  Colab reference models, ran the PatchTST and window-baseline seeds and the Lu and Kannan head and
  customer-weight ablations with paired CIs, prepared the Retailrocket, Taobao, and YOOCHOOSE datasets,
  ran the Retailrocket window benchmark, computed the new-to-user campaign baselines, and built the
  marketing-mix extension.

**Use of AI tools:** We used Claude (Anthropic), including Claude Code, to assist with debugging, syntax corrections, and code review. Commits made with this assistance carry a Co-Authored-By: Claude line.

## Setup

```bash
conda env create -f environment.yml
conda activate criteo-journey
```

For GPU training on Zaratan, install the PyTorch build that matches the cluster's CUDA modules.
TRACE experiments have their own requirements: `TRACE/requirements.txt`.

## Reproducibility rules

- Do not edit raw data.
- Save random seeds with every run; save metrics and figures under `results/`.
- Keep notebooks for exploration, figures and Colab runs; production preprocessing and training live in `src/` and `scripts/`.

## Key references

See [`docs/references.md`](docs/references.md).
