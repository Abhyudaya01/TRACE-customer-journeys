# Conversion PR-AUC with 95% user-bootstrap CI (user_test)

| Model | all (base rate 0.183%) | active_5plus (base rate 0.543%) | recent_click (base rate 0.776%) | next_new_campaign (base rate 1.568%) |
|---|---|---|---|---|
| gbdt_window | 0.0262 [0.0242, 0.0294] | 0.0518 [0.0459, 0.0594] | 0.0496 [0.0422, 0.0544] | 0.0320 [0.0282, 0.0367] |
| logistic_window | 0.0194 [0.0181, 0.0221] | 0.0381 [0.0330, 0.0418] | 0.0348 [0.0306, 0.0382] | 0.0281 [0.0242, 0.0305] |

Paired difference vs gbdt_window (all positions):

| Model | Metric | Difference [95% CI] | Share of replicates not better |
|---|---|---|---|
| logistic_window | pr_auc | -0.0068 [-0.0082, -0.0055] | 1.000 |
| logistic_window | pr_auc_lift | -3.7225 [-4.4624, -3.0227] | 1.000 |
| logistic_window | roc_auc | -0.0252 [-0.0264, -0.0242] | 1.000 |
| logistic_window | top_decile_gain | -0.0655 [-0.0702, -0.0619] | 1.000 |

PR-AUC divided by the subgroup's base rate (1.0x = random ranking), 95% CI. PR-AUC rises with prevalence, so compare subgroups with this table, not the one above.

| Model | all | active_5plus | recent_click | next_new_campaign |
|---|---|---|---|---|
| gbdt_window | 14.3x [13.3, 16.0] | 9.5x [8.5, 10.7] | 6.4x [5.5, 6.9] | 2.0x [1.8, 2.3] |
| logistic_window | 10.6x [10.0, 12.0] | 7.0x [6.2, 7.5] | 4.5x [4.0, 4.9] | 1.8x [1.6, 2.0] |

next_new_campaign uses the label window, so it is a descriptive slice, not a segment selectable in advance.
