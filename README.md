# Transformer-Based Customer Journey Prediction on the Criteo Attribution Dataset

DATA612 Group 3 project.

**Group members:** Shashank Ashoka, Rachel Huang, Abhyudaya Lohani

## Project objective

Given a customer's historical sequence of advertising touchpoints, predict:

1. which campaigns the customer will interact with in the next time window; and
2. whether the customer will convert.

The primary research direction adapts the heterogeneous multi-head self-attention Transformer from Lu & Kannan (2026) to the public Criteo Attribution Modeling for Bidding dataset.

## Planned models

### Baselines
- Hidden Markov Model (HMM)
- Long Short-Term Memory network (LSTM)

### Transformer models
- Lu & Kannan-style heterogeneous multi-head Transformer
- PatchTST
- iTransformer

### Exploratory extensions
- Self-supervised temporal contrastive learning inspired by TS2Vec / MoCo
- LoRA / parameter-efficient fine-tuning experiments
- DeepCausalMMM on synthetic MMM data

## TRACE experiments

For TRACE-specific forecasting, MTA, MBSR, component sensitivity, and parameter-matched experiments, see [`TRACE/README.md`](TRACE/README.md). The supplement distinguishes recorded results, independently retrained experiments and original-checkpoint verification, with explicit artifact requirements.

## Reproducing the results

[`docs/reproduce.md`](docs/reproduce.md) lists the exact command behind every row of the results
table (`results/tables/results.csv`), from the raw data to the confidence intervals, plus a
5-minute check of the whole pipeline on a 2% user sample:

```bash
python scripts/prepare_criteo.py --all-windows                     # data -> data/processed/
python scripts/run_baselines.py --data-dir data/processed/criteo_w12h --neg-rate 0.01 \
    --skip-campaign --save-predictions results/predictions          # logistic, GBDT, recency
python scripts/train_transformer.py --model lu_kannan --data-dir data/processed/criteo_w12h \
    --seed 1 --save-predictions results/predictions                 # also itransformer, patchtst, lstm
python scripts/evaluate_predictions.py --split chrono_test         # CIs, subgroups, results.csv (and user_test)
```

## Primary dataset

**Criteo Attribution Modeling for Bidding**
Measured on the full file (`criteo_attribution_dataset.tsv.gz`):
- 30.92 days of advertising traffic (62 twelve-hour / 124 six-hour windows)
- 16,468,027 impressions from 6,142,256 users
- 438,730 distinct conversions (by user + `conversion_id`; 236,331 attributed to Criteo)
- 675 anonymized campaigns

Note: the dataset page quotes ~45K conversions and ~700 campaigns; the counts above are what
the file actually contains. See `docs/design_notes.md` §1 for the full-data statistics.

The raw dataset should **not** be committed to GitHub. Download it separately and place it under `data/raw/`.

## Data pipeline

Planned workflow:

```text
Raw Criteo logs
      |
      v
sort by user + timestamp
      |
      v
construct customer histories
      |
      v
aggregate into 12-hour windows
(and compare 6-hour windows)
      |
      v
build campaign interaction features
+ future conversion labels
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

See [`docs/design_notes.md`](docs/design_notes.md) for table definitions, leakage rules,
split boundaries, scope tiers and the architecture proposal.

## Evaluation

### Conversion prediction
- PR-AUC
- ROC-AUC
- Balanced accuracy
- F1
- Binary cross-entropy
- Top-decile conversion rate
- Lift
- Gain

### Campaign prediction
- Precision@K
- Recall@K
- F1
- Binary cross-entropy

### Verification / ablations
- HMM and LSTM comparisons
- attention-head count (1-4)
- customer-specific weighting
- 6-hour vs. 12-hour windows
- multiple random seeds
- attention visualizations

## Repository structure

```text
.
├── configs/              # experiment configuration files
├── data/
│   ├── raw/              # downloaded source data (gitignored)
│   ├── interim/          # intermediate artifacts (gitignored)
│   └── processed/        # model-ready tensors/tables (gitignored)
├── docs/                 # proposal and project documentation
├── notebooks/            # EDA/figures only
├── results/
│   ├── figures/
│   └── tables/
├── scripts/              # runnable entry-point scripts
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── tests/
├── .gitignore
├── CONTRIBUTING.md
├── environment.yml
└── README.md
```

## Suggested team ownership

- **Shashank:** Transformer architecture, tuning, Zaratan runs, report/presentation lead
- **Rachel:** data preparation, optional MMM extension, baseline support
- **Abhyudaya:** repository/reproducibility, HMM/LSTM baselines, evaluation harness

Everyone should review pull requests and contribute to documentation.

## Setup

Create the environment:

```bash
conda env create -f environment.yml
conda activate criteo-journey
```

For GPU training on Zaratan, install the PyTorch build that matches the CUDA/module environment available on the cluster.

## Reproducibility rules

- Do not edit raw data.
- Use configuration files for experiment settings.
- Save random seeds in every experiment config.
- Save metrics and figures under `results/`.
- Keep notebooks for exploration/figures only; production preprocessing and training should live in `src/` or `scripts/`.
- Once the environment is stable on Zaratan, export an exact lock file for final reproducibility.

## Git workflow

Use one branch per task:

```bash
git checkout -b feature/criteo-preprocessing
git checkout -b feature/lstm-baseline
git checkout -b feature/heterogeneous-transformer
```

Open a pull request before merging substantial changes into `main`.

## Key references

See [`docs/references.md`](docs/references.md).

## Course note

Consider keeping the repository private while the course is active, depending on course policy, and making it public later if appropriate.
