# Conversion PR-AUC with 95% user-bootstrap CI (chrono_test)

| Model | all (base rate 0.188%) | active_5plus (base rate 0.468%) | recent_click (base rate 0.804%) | next_new_campaign (base rate 1.421%) |
|---|---|---|---|---|
| lu_kannan_amortized | 0.0278 [0.0265, 0.0295] | 0.0417 [0.0392, 0.0449] | 0.0527 [0.0508, 0.0601] | 0.0299 [0.0259, 0.0369] |
| lu_kannan_h1 | 0.0275 [0.0260, 0.0291] | 0.0412 [0.0385, 0.0443] | 0.0529 [0.0506, 0.0603] | 0.0296 [0.0255, 0.0361] |
| lu_kannan_h2 | 0.0255 [0.0242, 0.0268] | 0.0384 [0.0361, 0.0416] | 0.0490 [0.0464, 0.0548] | 0.0287 [0.0248, 0.0342] |
| lu_kannan_h3 | 0.0255 [0.0243, 0.0268] | 0.0384 [0.0357, 0.0403] | 0.0488 [0.0465, 0.0546] | 0.0285 [0.0248, 0.0342] |
| lu_kannan_uniform | 0.0275 [0.0261, 0.0290] | 0.0409 [0.0379, 0.0435] | 0.0522 [0.0487, 0.0584] | 0.0299 [0.0263, 0.0381] |
| patchtst | 0.0255 [0.0241, 0.0272] | 0.0406 [0.0376, 0.0439] | 0.0492 [0.0459, 0.0553] | 0.0293 [0.0256, 0.0356] |

Paired difference vs lu_kannan_uniform (all positions):

| Model | Metric | Difference [95% CI] | Share of replicates not better |
|---|---|---|---|
| lu_kannan_amortized | pr_auc | 0.0003 [-0.0003, 0.0012] | 0.096 |
| lu_kannan_amortized | pr_auc_lift | 0.1671 [-0.1484, 0.6141] | 0.096 |
| lu_kannan_amortized | roc_auc | -0.0007 [-0.0010, -0.0003] | 0.999 |
| lu_kannan_amortized | top_decile_gain | -0.0026 [-0.0054, -0.0004] | 0.994 |
| lu_kannan_h1 | pr_auc | -0.0000 [-0.0005, 0.0006] | 0.500 |
| lu_kannan_h1 | pr_auc_lift | -0.0030 [-0.2736, 0.3062] | 0.500 |
| lu_kannan_h1 | roc_auc | -0.0005 [-0.0008, -0.0001] | 0.998 |
| lu_kannan_h1 | top_decile_gain | -0.0008 [-0.0033, 0.0015] | 0.769 |
| lu_kannan_h2 | pr_auc | -0.0020 [-0.0028, -0.0012] | 1.000 |
| lu_kannan_h2 | pr_auc_lift | -1.0716 [-1.4956, -0.6547] | 1.000 |
| lu_kannan_h2 | roc_auc | -0.0072 [-0.0078, -0.0067] | 1.000 |
| lu_kannan_h2 | top_decile_gain | -0.0180 [-0.0211, -0.0148] | 1.000 |
| lu_kannan_h3 | pr_auc | -0.0020 [-0.0030, -0.0010] | 0.999 |
| lu_kannan_h3 | pr_auc_lift | -1.0628 [-1.6136, -0.5333] | 0.999 |
| lu_kannan_h3 | roc_auc | -0.0078 [-0.0084, -0.0073] | 1.000 |
| lu_kannan_h3 | top_decile_gain | -0.0220 [-0.0250, -0.0187] | 1.000 |
| patchtst | pr_auc | -0.0019 [-0.0024, -0.0014] | 1.000 |
| patchtst | pr_auc_lift | -1.0356 [-1.2981, -0.7526] | 1.000 |
| patchtst | roc_auc | -0.0233 [-0.0244, -0.0224] | 1.000 |
| patchtst | top_decile_gain | -0.0570 [-0.0620, -0.0539] | 1.000 |

PR-AUC divided by the subgroup's base rate (1.0x = random ranking), 95% CI. PR-AUC rises with prevalence, so compare subgroups with this table, not the one above.

| Model | all | active_5plus | recent_click | next_new_campaign |
|---|---|---|---|---|
| lu_kannan_amortized | 14.8x [14.1, 15.7] | 8.9x [8.4, 9.5] | 6.5x [6.4, 7.4] | 2.1x [1.9, 2.7] |
| lu_kannan_h1 | 14.7x [13.9, 15.5] | 8.8x [8.2, 9.4] | 6.6x [6.3, 7.5] | 2.1x [1.8, 2.6] |
| lu_kannan_h2 | 13.6x [12.9, 14.3] | 8.2x [7.8, 8.8] | 6.1x [5.8, 6.8] | 2.0x [1.8, 2.4] |
| lu_kannan_h3 | 13.6x [13.0, 14.3] | 8.2x [7.6, 8.6] | 6.1x [5.8, 6.8] | 2.0x [1.8, 2.4] |
| lu_kannan_uniform | 14.7x [13.9, 15.5] | 8.8x [8.1, 9.2] | 6.5x [6.1, 7.2] | 2.1x [1.9, 2.7] |
| patchtst | 13.6x [12.9, 14.5] | 8.7x [8.1, 9.3] | 6.1x [5.7, 6.9] | 2.1x [1.8, 2.6] |

next_new_campaign uses the label window, so it is a descriptive slice, not a segment selectable in advance.
