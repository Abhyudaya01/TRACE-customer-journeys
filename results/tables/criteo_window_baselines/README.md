# Window-feature GBDT and logistic regression (Criteo 12h)

`scripts/train_window_baselines.py` (the Colab baselines notebook's GBDT and logistic regression:
14 windows x 7 activity series, their sums, static + history features), run on Colab on
2026-11-30 at commit f7b03c7: GBDT seeds 1-3, logistic seed 1. Scored with
`scripts/evaluate_predictions.py` (1,000 user-bootstrap replicates, 500 for subgroups, 10% of
negatives per replicate); paired differences are against `gbdt_window`. The other models'
prediction files were not in this scoring run; compare with them through
`results/tables/results.csv` and the team summaries.

| Model | PR-AUC chronological | PR-AUC unseen users |
|---|---|---|
| `gbdt_window` (3 seeds) | 0.0259 [0.0246, 0.0277] (seeds 0.0261, 0.0261, 0.0254) | 0.0262 [0.0242, 0.0294] (0.0261, 0.0264, 0.0262) |
| `logistic_window` (1 seed) | 0.0192 [0.0183, 0.0203] | 0.0194 [0.0181, 0.0221] |

For comparison (3-seed means, results.csv): iTransformer 0.0291 / 0.0299, LSTM 0.0267 / 0.0262,
PatchTST 0.0255 / 0.0259, Lu & Kannan 0.0254 / 0.0269, and run_baselines.py's history-features-only
GBDT 0.0227 / 0.0248. The single-seed Colab runs gave 0.0256 / 0.0268 (GBDT) and 0.0193 / 0.0194
(logistic).
