# TRACE reproducibility supplement

DATA612 Group 3 — TRACE forecasting, retrospective attribution and multi-behavior sequential recommendation (MBSR).

This supplement preserves the original TRACE experiment scripts separately from the existing window-model baseline pipeline. The 22 archived scripts are byte-for-byte copies of the submitted experiment sources (see source_manifest.txt). Use the same checkpoint, split, feature flags and population for a reported number. **Do not mix validation and test rows or metrics from different checkpoints.**

## TA quick start: pretrained checkpoint verification

Use these notebooks before attempting any retraining. They are intended to restore the original model weights and evaluate the corresponding cached data.

| Task | Notebook | Required Drive folders |
|---|---|---|
| 12-hour conversion and campaign forecasting | [01_TRACE_12h_Forecasting_Cached.ipynb](notebooks/ta_verification/01_TRACE_12h_Forecasting_Cached.ipynb) | TRACE_TA_ARTIFACTS; TRACE_LK_ABLATION for optional Lu & Kannan |
| Multi-touch attribution | [02_TRACE_MTA.ipynb](notebooks/ta_verification/02_TRACE_MTA.ipynb) | TRACE_MTA_ABLATION |
| Multi-behavior sequential recommendation | [03_TRACE_MBSR.ipynb](notebooks/ta_verification/03_TRACE_MBSR.ipynb) | TRACE_BITRec |
| Frozen-encoder transfer learning | [04_TRACE_Frozen_Transfer.ipynb](transfer_learning/04_TRACE_Frozen_Transfer.ipynb) | TRACE_TA_ARTIFACTS, TRACE_LK_ABLATION, TRACE_BITRec; additional source checkpoints required |

### Checkpoint and dataset access

| Shared Drive folder | Contents |
|---|---|
| [TRACE_TA_ARTIFACTS](https://drive.google.com/drive/folders/1yixwELSvk4qUFKX1wfA7pZeR73UQ7OQf?usp=sharing) | Criteo forecasting checkpoints, evaluation arrays and reconstructed cache protocol |
| [TRACE_MTA_ABLATION](https://drive.google.com/drive/folders/18Dw_hCyk_sCGTuHU2Y122kT2tbikbUNv?usp=sharing) | Criteo, Criteo-Processed and Taobao attribution artifacts |
| [TRACE_BITRec](https://drive.google.com/drive/folders/1Yah0DOidZhvI2NdiF3AdnJaU0EQA4Pzt?usp=sharing) | RetailRocket and Taobao recommendation caches and checkpoints |
| [TRACE_LK_ABLATION](https://drive.google.com/drive/folders/1d1XjTlUkgXJRvndrPFASmNlqS2cYUJt5?usp=sharing) | Lu & Kannan public attribution data and forecasting checkpoint |

These links are supplied by the team in the requested folder order; folder identity and instructor access have not been independently verified. Use restricted Viewer access for authorized course staff, subject to dataset terms. Do not publish raw data or row-level predictions. In Drive, add shortcuts to the shared folders in My Drive under their exact names, or adjust the notebook paths to your accessible copies. Mount Drive in Colab, select a suitable GPU (BF16-capable for forecasting; sufficient memory/storage for the full Taobao checkpoint), and run the notebook cells in order. Check the artifact and split assertions before scoring. Save the generated aggregate outputs from /content/TRACE_TA_results/ before disconnecting.

The cached Criteo forecasting route does not require the missing original raw TSV or parquet metadata. The staged protocol was reconstructed from the original arrays: train label windows 1–43, validation 44–52, test 53–61; test 20,121,228 positions, 37,740 positives, 963,604 active positions. The original specialist, recovered campaign checkpoint and LightGBM file were staged locally against their expected fingerprints. Drive-side integrity and clean-runtime real-data execution are still to be checked. The cached route is for inference, not raw-data reconstruction or full retraining.

## Frozen Criteo encoder transfer learning

See [transfer-learning instructions](transfer_learning/README.md). The transfer code freezes the pretrained encoder while fitting target-domain embeddings/adapters and task-specific modules. Compare the recovered, supervised and JEPA-finetuned Criteo initializations on a common validation protocol and select independently by conversion AP (forecasting and MTA) or NDCG@10 (MBSR). Example targets are Lu & Kannan and RetailRocket; other datasets require the documented input adaptation. MTA touchpoint-removal scores are predictive sensitivity, not causal effects.

The recovered checkpoint is available in the forecasting bundle. Availability of supervised_best.pt and jepa_finetune_best.pt remains unverified; stage compatible source weights as described in the transfer README before running the full comparison. The code is designed to generate one selected adapted checkpoint per task: TRACE_forecast_frozen_best.pt, TRACE_mta_frozen_best.pt and TRACE_mbsr_frozen_best.pt. These three winners are **not yet available**: synthetic tests passed, but the new real-data comparison has not been run. Do not report selected encoders or transfer scores until measured.

## Setup (Google Colab)

Select a GPU runtime (BF16-capable GPU for full Taobao training; High-RAM for raw Criteo preprocessing). Mount Drive, then clone the repository:

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone -b trace-reproducibility https://github.com/Abhyudaya01/TRACE-customer-journeys.git /content/trace-course
%cd /content/trace-course
!python -m pip install -r TRACE/requirements.txt
!python TRACE/reproduce.py --self-test
```

Keep Colab's CUDA-compatible torch installation. Record the exact Python, NumPy, torch and CUDA versions with `python -m pip freeze` and `nvidia-smi`. Original runs used different environments (CPU, CUDA/BF16, FP32 evaluation); exact floating-point equality after retraining is not promised. This dependency list is a compatibility specification, not the original environment lock.

## First full end-to-end experiment: Criteo parameter-matched ablation

Download the original Criteo Attribution Modeling for Bidding dataset using the existing repository instructions ([download script](../scripts/download_criteo.sh)). Place the unmodified TSV.GZ file in Drive. Example:

```bash
python TRACE/reproduce.py a07-large --prepare --raw /content/drive/MyDrive/criteo_attribution_dataset.tsv.gz --root /content/drive/MyDrive/TRACE_MTA_REPRO --device cuda
```

This rebuilds the packed 866,914-journey cohort, verifies the original split and training-sample fingerprints, then trains four parameter-matched models on 524,288 training journeys for five epochs (seed 4601; full validation 86,685). The smaller experiment is `a07-small` (65,536 train, 16,384 validation, three epochs). After preparation omit --prepare; both runs resume from saved epoch checkpoints. Reported references are recorded in reference_metrics.json. The runner compares newly computed scores with the recorded reference, printing each absolute difference and failing if any exceeds --atol (default .002; this is a diagnostic tolerance, not evidence of significance). GPU retraining is not bitwise deterministic.

## Dataset access and staging

- Criteo raw: https://ailab.criteo.com/attribution-modeling-bidding-dataset/ (also see root README). Do not commit raw data.
- Lu & Kannan public attribution dataset: obtain the authors' public attribution_data.csv associated with *AI for Customer Journeys: A Transformer Approach*, DOI 10.1177/00222437251347268. A02 and A04 verify its original fingerprint.
- RetailRocket: https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset — events.csv.
- Taobao UserBehavior: https://tianchi.aliyun.com/dataset/649 — UserBehavior.csv. Distinct from Taobao Attribution (DCRMTA reconstructed click-proxy cohort).
- Criteo-Processed: obtain original CausalMTA author data archive; A06 adapters verify the original checkpoint and official prediction references.

Original Colab roots: /content/drive/MyDrive/TRACE_MTA_ABLATION (Criteo and Taobao attribution), /content/drive/MyDrive/TRACE_LK_ABLATION (Lu & Kannan), /content/drive/MyDrive/TRACE_BITRec (recommendation). Raw datasets, private row-level predictions, large checkpoints and derived caches are intentionally not committed. The team has supplied artifact folder links above; authorized access and end-to-end execution still require verification.

## Experiment commands

Run from repository root. Each line is an independent command. Use --root to stage a different copy where supported. The input files and hashes are enforced in the original scripts.

| Experiment | Command | Required inputs / scope |
|---|---|---|
| A02 L&K forecasting | python TRACE/reproduce.py a02 | attribution_data.csv, scratch_fold1_best.pt; fixed 4,096 validation users |
| A03 Criteo MTA | python TRACE/reproduce.py a03-criteo | original packed benchmark arrays, user_disjoint_splits.npz, original best checkpoint and validation NPZ under criteo/ |
| A03 Taobao MTA | python TRACE/reproduce.py a03-taobao | taobao/mta_cache_v1 and taobao/TRACE_Original (protocol, ids, best.pt); click-derived proxy |
| A04 L&K landmark | python TRACE/reproduce.py a04-train then a04-sensitivity | raw attribution_data.csv, new run directory; 6 epochs, select by AP |
| A05 RetailRocket MBSR | python TRACE/reproduce.py a05 --device cpu | original cache, epoch-27 checkpoint, audits and reference ranks; full validation 200,191 |
| A06 predictive marginal replay | python TRACE/reproduce.py a06-v2 --device cpu | CausalMTA-main.zip and processed_trace/ (checkpoint, source, predictions, protocol) |
| A06 author-adapter replay | python TRACE/reproduce.py a06-v3 --device cpu | same artifacts; retrospective test-label ROI; not prospective causal evidence |
| A07 matched controls | python TRACE/reproduce.py a07-large | packed arrays; optional --prepare --raw PATH; full validation |
| A08 Taobao MBSR sensitivity | python TRACE/reproduce.py a08 --checkpoint /content/drive/MyDrive/TRACE_BITRec/checkpoints/taobao_trace_b09f_pass1_v1/checkpoint_v2_189686.pt | original cache and final checkpoint; fixed validation sample |
| Taobao full evaluation | python TRACE/reproduce.py taobao-test --checkpoint PATH (or taobao-val) | same original cache and checkpoint; exact full-catalog FP32 |
| A09-A11 forecasting | python TRACE/reproduce.py a09-a11 --profile pilot --data PATH --raw PATH --cache /content/TRACE_forecasting_cache --out /content/drive/MyDrive/TRACE_Forecasting_Ablations --stages a09,a10,a11 --seeds 42 | original criteo_w12h_full event/position parquet layout; newly proposed studies, not completed report results |

A02/A03/A05/A08 are frozen inference sensitivity, not retrained ablations. A04 and A07 are independently trained; A04 selects a validation checkpoint. A09-A11 have synthetic tests only as of this archive. The TA verification notebooks and new transfer code are linked above. Historical training notebooks and some original benchmark artifacts are not included; these verification notebooks do not reproduce every historical training run. Do not interpret the synthetic smoke test as reproducing the report.

### Taobao recommendation

Original B09A v2, B09B, B09C, B09D, B09E, B09F v2 and A08 are archived in scripts/. The B09F v2 training code **requires an existing legacy or versioned checkpoint**; it is the continuation code, not a standalone scratch trainer. It also uses Colab Drive authentication and may prune old versioned checkpoints in its own run directory. Do not execute it on a shared instructor artifact directory. For verifying the paper's final scores, use taobao-test/taobao-val above (read-only on model weights, no optimizer steps). Original final SHA256: b9dcb0b64ff99872b40372342b45c4abcdc11ada136b2fd0852d9a003851e764. RetailRocket scripts B04–B08 use a shared notebook namespace. B09R restores the original frozen RetailRocket run in Colab.

## Required release artifacts before submission

1. Shared artifact links supplied above; confirm access from a different authorized account and verify Drive-side fingerprints, file sizes and versioned paths.
2. Original preprocessing notebooks/source and exact configuration for every main report table. Preserve the original data splits and the full forecasting parquet layout (not the baseline window layout).
3. Original per-experiment aggregate CSV/JSON metrics, environments, and the report-to-experiment mapping. The JSON here contains recorded reference numbers for A07, A08 and Taobao full evaluation, not newly reproduced results.
4. Execute the self-test and at least one real-data end-to-end run from a clean runtime. Record outputs and tolerances. The newly added dispatcher and raw preprocessing adapter have not yet been validated on the full datasets.

See the original [baseline reproduction guide](../docs/reproduce.md) for the team's window models, preparation and scoring. The existing pipeline is unchanged.
