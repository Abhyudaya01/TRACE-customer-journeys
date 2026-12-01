# Conversion PR-AUC with 95% user-bootstrap CI (user_test)

| Model | all (base rate 0.183%) | active_5plus (base rate 0.543%) | recent_click (base rate 0.776%) | next_new_campaign (base rate 1.568%) |
|---|---|---|---|---|
| lu_kannan_amortized | 0.0307 [0.0283, 0.0335] | 0.0535 [0.0466, 0.0622] | 0.0566 [0.0493, 0.0652] | 0.0331 [0.0309, 0.0406] |
| lu_kannan_h1 | 0.0303 [0.0281, 0.0329] | 0.0530 [0.0470, 0.0609] | 0.0562 [0.0488, 0.0642] | 0.0331 [0.0310, 0.0407] |
| lu_kannan_h2 | 0.0260 [0.0243, 0.0284] | 0.0461 [0.0417, 0.0519] | 0.0480 [0.0425, 0.0536] | 0.0310 [0.0280, 0.0359] |
| lu_kannan_h3 | 0.0259 [0.0241, 0.0284] | 0.0458 [0.0412, 0.0519] | 0.0478 [0.0421, 0.0530] | 0.0310 [0.0278, 0.0354] |
| lu_kannan_uniform | 0.0301 [0.0279, 0.0327] | 0.0518 [0.0453, 0.0592] | 0.0552 [0.0488, 0.0638] | 0.0327 [0.0299, 0.0394] |
| patchtst | 0.0258 [0.0240, 0.0294] | 0.0517 [0.0455, 0.0619] | 0.0495 [0.0419, 0.0562] | 0.0310 [0.0279, 0.0356] |

Paired difference vs lu_kannan_uniform (all positions):

| Model | Metric | Difference [95% CI] | Share of replicates not better |
|---|---|---|---|
| lu_kannan_amortized | pr_auc | 0.0005 [0.0002, 0.0011] | 0.002 |
| lu_kannan_amortized | pr_auc_lift | 0.3001 [0.1003, 0.6105] | 0.002 |
| lu_kannan_amortized | roc_auc | -0.0005 [-0.0008, -0.0002] | 1.000 |
| lu_kannan_amortized | top_decile_gain | -0.0011 [-0.0034, 0.0009] | 0.887 |
| lu_kannan_h1 | pr_auc | 0.0002 [-0.0002, 0.0008] | 0.142 |
| lu_kannan_h1 | pr_auc_lift | 0.1335 [-0.0959, 0.4218] | 0.142 |
| lu_kannan_h1 | roc_auc | -0.0008 [-0.0011, -0.0004] | 1.000 |
| lu_kannan_h1 | top_decile_gain | -0.0014 [-0.0036, 0.0016] | 0.784 |
| lu_kannan_h2 | pr_auc | -0.0041 [-0.0047, -0.0031] | 1.000 |
| lu_kannan_h2 | pr_auc_lift | -2.2219 [-2.5783, -1.7181] | 1.000 |
| lu_kannan_h2 | roc_auc | -0.0099 [-0.0104, -0.0092] | 1.000 |
| lu_kannan_h2 | top_decile_gain | -0.0283 [-0.0314, -0.0250] | 1.000 |
| lu_kannan_h3 | pr_auc | -0.0042 [-0.0047, -0.0033] | 1.000 |
| lu_kannan_h3 | pr_auc_lift | -2.3026 [-2.5748, -1.7848] | 1.000 |
| lu_kannan_h3 | roc_auc | -0.0106 [-0.0112, -0.0099] | 1.000 |
| lu_kannan_h3 | top_decile_gain | -0.0293 [-0.0329, -0.0263] | 1.000 |
| patchtst | pr_auc | -0.0043 [-0.0045, -0.0026] | 1.000 |
| patchtst | pr_auc_lift | -2.3288 [-2.4593, -1.4140] | 1.000 |
| patchtst | roc_auc | -0.0307 [-0.0317, -0.0295] | 1.000 |
| patchtst | top_decile_gain | -0.0821 [-0.0860, -0.0773] | 1.000 |

PR-AUC divided by the subgroup's base rate (1.0x = random ranking), 95% CI. PR-AUC rises with prevalence, so compare subgroups with this table, not the one above.

| Model | all | active_5plus | recent_click | next_new_campaign |
|---|---|---|---|---|
| lu_kannan_amortized | 16.7x [15.6, 18.3] | 9.9x [8.7, 11.4] | 7.3x [6.4, 8.3] | 2.1x [2.0, 2.6] |
| lu_kannan_h1 | 16.6x [15.4, 18.0] | 9.8x [8.7, 11.2] | 7.2x [6.3, 8.2] | 2.1x [2.0, 2.6] |
| lu_kannan_h2 | 14.2x [13.3, 15.5] | 8.5x [7.8, 9.5] | 6.2x [5.5, 6.9] | 2.0x [1.8, 2.3] |
| lu_kannan_h3 | 14.1x [13.3, 15.5] | 8.4x [7.7, 9.5] | 6.2x [5.5, 6.8] | 2.0x [1.8, 2.3] |
| lu_kannan_uniform | 16.4x [15.3, 17.9] | 9.5x [8.4, 10.8] | 7.1x [6.3, 8.2] | 2.1x [1.9, 2.5] |
| patchtst | 14.1x [13.2, 16.0] | 9.5x [8.4, 11.2] | 6.4x [5.4, 7.1] | 2.0x [1.8, 2.3] |

next_new_campaign uses the label window, so it is a descriptive slice, not a segment selectable in advance.
