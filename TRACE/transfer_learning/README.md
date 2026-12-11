# TRACE — Frozen Criteo encoder transfer

This is an additional, **new transfer experiment**, not a replay of the published course-report results. The three original TA verification notebooks remain the entry points for reproducing the already-trained models. The transfer suite adapts the same Criteo-trained TRACE representation to three downstream tasks; it does not use LightGBM weights as encoder weights.

## Source checkpoints (three candidates, same comparison for each task)

| Source | Original file | Status |
|---|---|---|
| Original recovered TRACE | `full_recovered_223712_best.pt` | Two copies were located in the user's Drive inventory. Verify SHA-256 `744052ed9d2ce96e84a202f36ca259327222ddf3de5cb94690425e7b062099f5`. |
| Supervised TRACE | `supervised_best.pt` | Original filename confirmed in notebook 14; availability and hash not yet verified. |
| JEPA-finetuned TRACE | `jepa_finetune_best.pt` | Original filename confirmed in notebook 14; availability and hash not yet verified. |

Upload the missing original checkpoints from local storage to `MyDrive/TRACE_TA_ARTIFACTS/transfer_sources/`. Do not rename other checkpoints to these names. The script records SHA-256 for all three, rejects duplicate contents and incompatible core configurations/keys, and requires the original recovered checkpoint hash when that filename is used. It does not certify the provenance of the other two sources until their original hashes are supplied. No need to upload the existing recovered checkpoint again: point the notebook at the verified existing copy.

## Run on Google Colab

Open `04_TRACE_Frozen_Transfer.ipynb` in a GPU runtime. Run the setup, self-test, source search, and task cells. Set the three explicit paths in the configuration cell. The notebook writes the Python source into `/content/trace_frozen_transfer`; it needs no repository imports. Keep original checkpoint files read-only. Results go into a new output directory in Drive. If rerunning, choose a new output directory (no resume in this transfer pilot).

Alternatively from the extracted folder:

```bash
python -m pip install numpy pandas scikit-learn
# Keep Colab's existing CUDA-compatible PyTorch.
python self_test.py
python finetune_trace.py --task forecast --checkpoints /path/full_recovered_223712_best.pt /path/supervised_best.pt /path/jepa_finetune_best.pt --attribution /path/attribution_data.csv --out /path/transfer_run --device cuda
python finetune_trace.py --task mta --checkpoints /path/full_recovered_223712_best.pt /path/supervised_best.pt /path/jepa_finetune_best.pt --attribution /path/attribution_data.csv --landmark 2018-07-22 --out /path/transfer_run --device cuda
python finetune_trace.py --task mbsr --checkpoints /path/full_recovered_223712_best.pt /path/supervised_best.pt /path/jepa_finetune_best.pt --rr-cache /path/retailrocket_v1 --out /path/transfer_run --device cuda
```

## Target tasks and data

| Task | Target dataset | Primary validation selection metric |
|---|---|---|
| 12-hour forecasting | Lu & Kannan public attribution dataset | Conversion AP; channel macro AP and conversion AUC also reported |
| Multi-touch attribution | Lu & Kannan public attribution dataset, fixed landmark conversion prediction and signed touchpoint-removal sensitivity | Conversion AP; AUC also reported |
| Multi-behavior sequential recommendation | RetailRocket original cached event data and vocabulary | NDCG@10; full-catalog HR@10/50, NDCG@50, MRR and behavior accuracy also reported |

For forecasting and MTA, use `MyDrive/TRACE_LK_ABLATION/attribution_data.csv` (already present in the Drive inventory). Another attribution dataset may be used if converted to the following schema with correct impression and conversion timestamps, an explicit observation period and user identifiers:

```csv
cookie,time,interaction,conversion,channel
u1,2018-07-01T10:00:00Z,impression,0,Search
u1,2018-07-02T13:00:00Z,impression,0,Display
u1,2018-07-03T15:00:00Z,conversion,1,Search
```

This tiny example illustrates the format, not sufficient training data. Only `impression` events are included in the history; `conversion` events supply outcome labels, not model features. Channel vocabulary is fitted on training users only, unseen channels are OOV. The script assumes the CSV is a complete observation log between its minimum and maximum timestamp; adapt explicit observation boundaries if the source has censoring or missing periods. The default split is 70/15/15 by user, seed 42, distinct from the original report protocol; forecasting uses complete global 12-hour windows, MTA excludes users converted before a common landmark and users without historical impressions. The MTA explanation is a signed difference in predicted probability after removing a touchpoint, **not causal attribution**. Set `--landmark` to an appropriate predeclared UTC cutoff for a different dataset. Neither click nor cost is used in the attribution domain. RetailRocket uses its original train/validation/test positions (per-user temporal split), fixed uniform subsets, exact training vocabulary and full-catalog evaluation. Previous views/cart/purchases are the historical behavior inputs. It cannot be replaced with an advertising-only CSV and still be called item-level MBSR.

RetailRocket cache location already present: `MyDrive/TRACE_BITRec/caches/retailrocket_v1/`. The original cache protocol SHA-256 and all used arrays are checked before training.

## What is frozen and what is trained?

The original TRACE core (input projection, positional embeddings, relational Transformer blocks, context projection, engagement/sequence pooling, adaptive fusion and normalization) is restored with strict key and shape checks. It stays in evaluation mode and requires no parameter gradients; its tensor fingerprint must match before and after training. New target-domain token/behavior embeddings, a context-input adapter, task experts/gates and task-specific output heads are trained. Source campaign IDs and category tables are not reused as target IDs. In the target domain the missing categories are neutral zeros. This is **frozen-core transfer with trainable adapters and heads**, not full-model fine-tuning or LoRA, and not the historical transfer experiment. Different source vocabularies are explicitly removed, not silently loaded with `strict=False`.

For all three candidate sources use the same seed, input examples, architecture, training objective, epoch budget and validation metric. The default pilot caps training at 65,536 positions, validation and test at 16,384 each (or all eligible positions when fewer exist), three epochs and batch size 128. Forecasting conversion BCE uses a training-only class-weight cap of 100; channel BCE is added. MBSR uses 256 sampled negatives for training item ranking and behavior cross-entropy; validation and held-out test use FP32 exact full-catalog rank, unknown targets count as misses. Source and target task configuration hashes and selected validation epoch are logged. The test is evaluated only after selection, and only for the winning source. It is not used for checkpoint selection. Single-seed pilot results are not evidence of statistical significance; use prespecified independent seeds for a stronger comparison. Keep all candidate results, including unfavorable outcomes.

## Output checkpoints for the TA

| Task | Result checkpoint (generated after running, not included yet) | Selection |
|---|---|---|
| Forecasting | `forecast/TRACE_forecast_frozen_best.pt` | Highest validation conversion AP among the three candidates |
| MTA | `mta/TRACE_mta_frozen_best.pt` | Highest validation conversion AP among the three candidates |
| MBSR | `mbsr/TRACE_mbsr_frozen_best.pt` | Highest validation NDCG@10 among the three candidates |

Each checkpoint contains the full adapted model state, core config, dataset protocol, source checkpoint SHA-256, best epoch, validation record and held-out test metrics. `selection.json` identifies the winning source and the final checkpoint hash. Each candidate has its own `best.pt` and `result.json`. The MTA task also writes a signed occlusion example. To restore a selected checkpoint in Python, after importing `Transfer` from `finetune_trace.py`:

```python
import torch
from finetune_trace import Transfer
ck = torch.load('TRACE_mta_frozen_best.pt', map_location='cpu', weights_only=True)
model = Transfer(ck['n_tokens'], ck['n_classes'], ck['task'])
model.load_state_dict(ck['model'], strict=True)
model.eval()
# Construct input batches with the recorded target data protocol and vocabulary.
```

Do not claim a particular encoder wins before running the comparison. Synthetic checkpoint loading, batch construction, forward/backward, and frozen-core fingerprint tests passed locally. Real-data transfer training and all three winner checkpoints are pending; original source files and instructor access must be verified. The existing A02/A03/A05/A08 sensitivity and TA inference notebooks are independent of this new pilot.
