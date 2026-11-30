# Reproducing the results

Every number in `results/tables/results.csv` (and the CI and subgroup tables next to it) comes
from the commands below, run from the repo root. Each training script saves test predictions as
`results/predictions/<model>__seed<k>__<chrono_test|user_test>.parquet` plus a `.meta.json`
sidecar (config, history, script, hardware, GPU-hours, git commit). One scorer turns all of them
into the tables. Nobody edits the tables by hand (`docs/results_table.md`).

```text
raw Criteo log ──► prepare_criteo.py ──► data/processed/criteo_w12h/  (12h windows, labels, splits)
                                              │
     ┌────────────────────────────────────────┼─────────────────────────────────────┐
run_baselines.py               train_transformer.py                        train_darnn.py
(logistic, GBDT, recency)      (Lu & Kannan, iTransformer, PatchTST, LSTM) (DARNN)
     └──────────────► results/predictions/*.parquet + .meta.json ◄──────────────────┘
                                              │
                               evaluate_predictions.py (user-bootstrap CIs, subgroups)
                                              │
              results/tables/results.csv, conversion_ci_*, conversion_summary_*.md
```

## 0. Quick check: the whole pipeline in about 5 minutes

On the 2% user sample, CPU or any GPU. It writes to `results/quickcheck/`, never to the shared tables.

```bash
conda env create -f environment.yml && conda activate criteo-journey
bash scripts/download_criteo.sh                                            # -> data/raw/
python scripts/prepare_criteo.py --user-sample 50 --tag smoke              # -> data/processed/criteo_w12h_smoke/
python scripts/train_transformer.py --model lu_kannan --data-dir data/processed/criteo_w12h_smoke \
    --seed 1 --epochs 2 --out-dir results/quickcheck/train --save-predictions results/quickcheck/predictions
python scripts/evaluate_predictions.py --data-dir data/processed/criteo_w12h_smoke --split chrono_test \
    --pred-dir results/quickcheck/predictions --out-dir results/quickcheck/eval --reference lu_kannan \
    --n-boot 50 --subgroup-n-boot 50
cat results/quickcheck/eval/conversion_summary_chrono_test.md
pytest                                                                     # leakage, split and model tests
```

## 1. Data (CPU)

```bash
bash scripts/download_criteo.sh
python scripts/prepare_criteo.py --check-only        # schema, separator, timestamp unit
python scripts/prepare_criteo.py --all-windows       # -> criteo_w12h/ (main) and criteo_w6h/
python scripts/build_finer_history.py                # -> criteo_w6h_in_w12h/ (6h input, 12h targets)
python scripts/dataset_stats.py --data-dir data/processed/criteo_w12h   # report statistics and figures
```

On Zaratan: `sbatch scripts/zaratan/prepare_criteo.sbatch`. Expected: 125,971,114 positions and
231,004 positives in `criteo_w12h`.

## 2. Models and their rows in `results.csv`

All models train on every positive plus 1% of negatives (`--neg-rate 0.01`). The seed draws
the negative sample and seeds the model. Window models: at most 10 epochs, early stopping with
patience 2, best epoch kept. On Zaratan the GPU jobs use a MIG slice (`gpu:a100_1g.5gb`).

| `model` in results.csv | Seeds | In table | Command (Zaratan job) |
|---|---|---|---|
| `logistic`, `recency` | 42 | ✅ | `python scripts/run_baselines.py --data-dir data/processed/criteo_w12h --neg-rate 0.01 --skip-campaign --save-predictions results/predictions --out-dir results/tables/baselines_neg001` (`baselines_ci.sbatch`) |
| `gbdt` | 42, 2, 3 | ✅ | the same command (seed 42), then `--models gbdt --seed 2` / `3 --skip-recency-predictions` (`baselines_seeds.sbatch`) |
| `itransformer` | 1, 2, 3 | ✅ | `python scripts/train_transformer.py --model itransformer --data-dir data/processed/criteo_w12h --seed K --save-predictions results/predictions` (`train_window_model.sbatch itransformer criteo_w12h "1 2 3"`) |
| `lu_kannan` | 1, 2, 3 | ✅ | same with `--model lu_kannan` |
| `lstm` | 1, 2, 3 | ✅ | same with `--model lstm` |
| `patchtst` | 1, 2, 3 | pending | same with `--model patchtst` |
| `itransformer_w6h` | 1 | ✅ | same with `--data-dir data/processed/criteo_w6h_in_w12h` (window-length ablation, `docs/window_length_ablation.md`) |
| `lu_kannan_h1`, `_h2`, `_h3` | 1 | pending | `--model lu_kannan --seed 1 --heads 1 2 3` (head ablation; `lu_kannan` seed 1 is heads = 4) |
| `lu_kannan_uniform`, `_amortized` | 1 | pending | `--model lu_kannan --seed 1 --weighting uniform amortized` (customer-weighting ablation; `lu_kannan` = `per_user`) |
| `darnn` | 1 | pending | `sbatch scripts/zaratan/train_darnn.sbatch` (`docs/darnn_protocol.md`) |

The Zaratan job for any window model is
`sbatch scripts/zaratan/train_window_model.sbatch <model> <dataset> "<seeds>" "<extra args>"`.
On Colab the same `train_transformer.py` commands work; full Criteo needs a High-RAM runtime
(about 100 GB), and an A100 is fastest (`scripts/README.md`).

## 3. Scoring (CPU)

```bash
python scripts/evaluate_predictions.py --data-dir data/processed/criteo_w12h --split chrono_test \
    --n-boot 1000 --subgroup-n-boot 500 --neg-frac 0.1 --n-jobs 8
python scripts/evaluate_predictions.py --data-dir data/processed/criteo_w12h --split user_test \
    --n-boot 1000 --subgroup-n-boot 500 --neg-frac 0.1 --n-jobs 8
```

Zaratan: `sbatch scripts/zaratan/evaluate_predictions.sbatch chrono_test` (and `user_test`).
Seeds of the same model are averaged; CIs resample users (1,000 replicates); paired
differences are against `itransformer` by default (`--reference`).

## 4. Benchmark datasets (Retailrocket, Taobao, YOOCHOOSE)

Build the data with `notebooks/colab/data_prep/{Retailrocket,Taobao,YOOCHOOSE}_DataPrep_Colab.ipynb`
(same preprocessing code as Criteo; summaries in `results/tables/benchmarks/`). Then train with
14 windows of history (`--lookback-windows 14`) and score each dataset into its own table. The
commands are in `scripts/README.md` ("Benchmark datasets").

## 5. Other results

- **Colab reference runs (single seed):** `notebooks/colab/training/*.ipynb` produced
  `results/tables/colab_v2/`. `scripts/train_transformer.py` reproduces them exactly on synthetic
  data with `--seed 42 --model-seed 0` (LSTM: `--epochs 8`); `tests/test_train_transformer.py`.
- **MMM extension:** `notebooks/MMM_PySiMMMulator.ipynb` (DeepCausalMMM on PySiMMMulator data,
  5 seeds) -> `results/tables/fit_metrics_per_seed.csv`, `roi_*.csv`, `results/figures/roi_true_vs_estimated.png`.
- **STAJT:** see `STAJT/README.md`. It is not in `results.csv` until its test predictions are
  saved in the shared format above.

## What can differ on a rerun

- GPU runs use bf16 autocast and non-deterministic CUDA kernels, so metrics can move in the
  last digits between machines. The differences between seeds are much larger (see the CIs).
- Everything else is seeded: the negative sample, model initialisation, shuffling, bootstrap
  replicates (`evaluate_predictions.py --seed 612`) and the campaign evaluation sample.
