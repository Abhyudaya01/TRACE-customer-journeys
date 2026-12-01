# Retailrocket benchmark (12h windows)

Retailrocket e-commerce events turned into the same 12h tables as Criteo by
`notebooks/colab/data_prep/Retailrocket_DataPrep_Colab.ipynb` (purchases = conversions, 675
item categories = "campaigns"); dataset summary in `../retailrocket_w12h_meta.json`.
22.7M positions, 1.4M users, 3,659 positives (0.016%).

Run on Colab (A100) on 2026-11-30 at commit 2390b28, one seed per model, the same settings as
Criteo (1% negatives, 10 epochs, patience 2) with 14 windows of history:

```bash
D=/content/drive/MyDrive/DATA612_data; B=retailrocket_w12h
for m in lu_kannan itransformer patchtst lstm; do
  python scripts/train_transformer.py --model $m --data-dir $D/processed/$B --lookback-windows 14 \
      --seed 1 --out-dir $D/results/benchmarks/$B/$m --save-predictions $D/predictions/$B
done
python scripts/train_transformer.py --model lu_kannan --weighting uniform --data-dir $D/processed/$B \
    --lookback-windows 14 --seed 1 --out-dir $D/results/benchmarks/$B/lu_kannan --save-predictions $D/predictions/$B
python scripts/run_baselines.py --data-dir $D/processed/$B --neg-rate 0.01 \
    --out-dir $D/results/benchmarks/$B/baselines --save-predictions $D/predictions/$B
for sp in chrono_test user_test; do
  python scripts/evaluate_predictions.py --data-dir $D/processed/$B --split $sp --pred-dir $D/predictions/$B \
      --out-dir $D/results/benchmarks/$B/eval --n-boot 1000 --subgroup-n-boot 500 --neg-frac 0.1 --n-jobs 8
done
```

Files: `results.csv` (point metrics, one row per model and split), `conversion_summary_*.md`
(95% user-bootstrap CIs, subgroups, paired differences vs iTransformer),
`baselines_retailrocket_w12h.md` (baseline and campaign-baseline tables).

## Results (test PR-AUC, chronological / unseen users)

| Model | PR-AUC | vs iTransformer, paired 95% CI (chrono / unseen) |
|---|---|---|
| PatchTST | 0.1217 / 0.1114 | +0.0090 [+0.0004, +0.0449] / +0.0068 [−0.0138, +0.0079] |
| iTransformer | 0.1126 / 0.1046 | reference |
| Lu & Kannan, uniform weights | 0.1062 / 0.0945 | −0.0064 [−0.0393, +0.0154] / −0.0101 [−0.0397, −0.0060] |
| LSTM | 0.0908 / 0.0757 | −0.0219 [−0.0432, +0.0079] / −0.0289 [−0.0878, −0.0112] |
| Lu & Kannan (per-customer weights, main) | 0.0899 / 0.0886 | −0.0227 [−0.0560, −0.0007] / −0.0160 [−0.0661, −0.0095] |
| GBDT | 0.0889 / 0.0846 | −0.0237 [−0.0511, +0.0034] / −0.0200 [−0.0485, +0.0024] |
| Logistic | 0.0705 / 0.0662 | |
| Recency | 0.0322 / 0.0193 | |

Lu & Kannan uniform minus per-customer weights (paired, `--reference lu_kannan`):
+0.0163 [−0.0102, +0.0421] chronological, +0.0059 [−0.0003, +0.0381] unseen users.

## Reading these numbers

- Only 480 (chronological) and 533 (unseen-user) test positives, so CIs are wide and most
  gaps are not significant. One seed per model.
- PatchTST and iTransformer are the top two; Lu & Kannan with per-customer weights is
  significantly below iTransformer on both splits, as on Criteo.
- Removing per-customer weights helps in the same direction as on Criteo (where it is
  significant), but here the CIs include zero. With per-customer weights, Lu & Kannan again
  peaks at epoch 3 and then overfits; with uniform weights it trains to epoch 7-10.
- Campaigns: as on Criteo, ranking the user's own past categories (Recall@10 0.645) beats
  every model (iTransformer 0.46, Lu & Kannan 0.34-0.36).
- PR-AUC is not comparable with Criteo's: the base rate is 0.014-0.016% here vs 0.18-0.19%.
