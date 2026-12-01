# PatchTST seeds and the Lu & Kannan ablations (Criteo 12h)

Scored on Colab on 2026-11-30 with `scripts/evaluate_predictions.py` (1,000 user-bootstrap
replicates, 500 for subgroups, 10% of negatives per replicate), from the 16 prediction files of
these runs (`scripts/train_transformer.py`, Colab A100, commit 2390b28):

- `patchtst`: seeds 1-3 (main configuration: patches 2:2, 4 heads)
- `lu_kannan_h1`, `_h2`, `_h3`: head ablation, seed 1 (per-customer weights; `lu_kannan` seed 1 = 4 heads)
- `lu_kannan_uniform`, `lu_kannan_amortized`: customer-weighting ablation, 4 heads, seed 1
  (`lu_kannan` = `per_user`)

Paired differences (`conversion_diff_*`) are against `lu_kannan_uniform`, the same model without
per-customer weights. The other models' prediction files were not in this scoring run, so
comparisons with them use `results/tables/results.csv` (point metrics) and the team summaries in
`results/tables/conversion_summary_*.md`. The point metrics of all 16 files are also rows of
`results/tables/results.csv`.

Main finding: per-customer head weights (`per_user`, 2-4 heads) are significantly worse than the
same model without them (`uniform`): PR-AUC -0.0020 [-0.0028, -0.0012] chronological and
-0.0041 [-0.0047, -0.0031] unseen users for 2 heads, the same for 3. One head (no weighting
possible) and amortized weights (from the customer's history) tie with `uniform`. With
per-customer weights the model overfits within 1-3 epochs; without them it trains for 6-10.
