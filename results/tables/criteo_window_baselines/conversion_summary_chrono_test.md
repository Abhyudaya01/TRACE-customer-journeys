# Conversion PR-AUC with 95% user-bootstrap CI (chrono_test)

| Model | all (base rate 0.188%) | active_5plus (base rate 0.468%) | recent_click (base rate 0.804%) | next_new_campaign (base rate 1.421%) |
|---|---|---|---|---|
| gbdt_window | 0.0259 [0.0246, 0.0277] | 0.0410 [0.0382, 0.0439] | 0.0499 [0.0468, 0.0560] | 0.0299 [0.0275, 0.0401] |
| logistic_window | 0.0192 [0.0183, 0.0203] | 0.0304 [0.0288, 0.0329] | 0.0354 [0.0330, 0.0389] | 0.0267 [0.0239, 0.0332] |

Paired difference vs gbdt_window (all positions):

| Model | Metric | Difference [95% CI] | Share of replicates not better |
|---|---|---|---|
| logistic_window | pr_auc | -0.0067 [-0.0077, -0.0058] | 1.000 |
| logistic_window | pr_auc_lift | -3.5937 [-4.0987, -3.1002] | 1.000 |
| logistic_window | roc_auc | -0.0287 [-0.0298, -0.0275] | 1.000 |
| logistic_window | top_decile_gain | -0.0609 [-0.0641, -0.0563] | 1.000 |

PR-AUC divided by the subgroup's base rate (1.0x = random ranking), 95% CI. PR-AUC rises with prevalence, so compare subgroups with this table, not the one above.

| Model | all | active_5plus | recent_click | next_new_campaign |
|---|---|---|---|---|
| gbdt_window | 13.8x [13.1, 14.7] | 8.8x [8.2, 9.4] | 6.2x [5.8, 6.9] | 2.1x [2.0, 2.9] |
| logistic_window | 10.2x [9.8, 10.8] | 6.5x [6.2, 7.0] | 4.4x [4.1, 4.8] | 1.9x [1.7, 2.4] |

next_new_campaign uses the label window, so it is a descriptive slice, not a segment selectable in advance.
