# Conversion PR-AUC with 95% user-bootstrap CI (user_test)

| Model | all (base rate 0.016%) | active_5plus (base rate 0.242%) | recent_click (base rate 1.138%) | next_new_campaign (base rate 3.358%) |
|---|---|---|---|---|
| gbdt | 0.0846 [0.0422, 0.2048] | 0.2408 [0.0856, 0.3014] | 0.2062 [0.0519, 0.3509] | 0.3928 [0.2291, 0.6000] |
| itransformer | 0.1046 [0.0462, 0.2382] | 0.3162 [0.1198, 0.4992] | 0.2414 [0.0682, 0.3752] | 0.3873 [0.2128, 0.5921] |
| logistic | 0.0662 [0.0254, 0.1292] | 0.2171 [0.0754, 0.4150] | 0.1405 [0.0442, 0.2216] | 0.3471 [0.1832, 0.5686] |
| lstm | 0.0757 [0.0310, 0.1515] | 0.2225 [0.0734, 0.3929] | 0.1836 [0.0516, 0.3026] | 0.3864 [0.2383, 0.6057] |
| lu_kannan | 0.0886 [0.0347, 0.1735] | 0.2752 [0.0967, 0.4407] | 0.2030 [0.0612, 0.3412] | 0.3778 [0.2146, 0.5923] |
| lu_kannan_uniform | 0.0945 [0.0376, 0.2116] | 0.2826 [0.1000, 0.4580] | 0.2089 [0.0644, 0.3606] | 0.3862 [0.2246, 0.6004] |
| patchtst | 0.1114 [0.0435, 0.2381] | 0.3368 [0.1129, 0.5465] | 0.2663 [0.0732, 0.4463] | 0.3867 [0.2053, 0.5906] |
| recency | 0.0193 [0.0056, 0.0422] | 0.0562 [0.0126, 0.2397] | 0.0911 [0.0347, 0.1091] | 0.2200 [0.0867, 0.4335] |

Paired difference vs itransformer (all positions):

| Model | Metric | Difference [95% CI] | Share of replicates not better |
|---|---|---|---|
| gbdt | pr_auc | -0.0200 [-0.0485, 0.0024] | 0.953 |
| gbdt | pr_auc_lift | -128.2323 [-291.2086, 17.0663] | 0.953 |
| gbdt | roc_auc | -0.0088 [-0.0134, -0.0048] | 1.000 |
| gbdt | top_decile_gain | -0.0375 [-0.0602, -0.0165] | 1.000 |
| logistic | pr_auc | -0.0384 [-0.1139, -0.0187] | 1.000 |
| logistic | pr_auc_lift | -246.0290 [-672.1532, -127.5784] | 1.000 |
| logistic | roc_auc | -0.0130 [-0.0183, -0.0082] | 1.000 |
| logistic | top_decile_gain | -0.0338 [-0.0586, -0.0132] | 1.000 |
| lstm | pr_auc | -0.0289 [-0.0878, -0.0112] | 1.000 |
| lstm | pr_auc_lift | -184.9977 [-518.2901, -82.7191] | 1.000 |
| lstm | roc_auc | -0.0081 [-0.0117, -0.0051] | 1.000 |
| lstm | top_decile_gain | -0.0281 [-0.0492, -0.0099] | 0.998 |
| lu_kannan | pr_auc | -0.0160 [-0.0661, -0.0095] | 0.997 |
| lu_kannan | pr_auc_lift | -102.6420 [-388.1954, -66.6591] | 0.997 |
| lu_kannan | roc_auc | -0.0063 [-0.0099, -0.0027] | 1.000 |
| lu_kannan | top_decile_gain | -0.0094 [-0.0283, 0.0101] | 0.843 |
| lu_kannan_uniform | pr_auc | -0.0101 [-0.0397, -0.0060] | 0.999 |
| lu_kannan_uniform | pr_auc_lift | -64.9792 [-236.2512, -44.7215] | 0.999 |
| lu_kannan_uniform | roc_auc | -0.0056 [-0.0104, -0.0015] | 0.995 |
| lu_kannan_uniform | top_decile_gain | -0.0019 [-0.0217, 0.0211] | 0.549 |
| patchtst | pr_auc | 0.0068 [-0.0138, 0.0079] | 0.562 |
| patchtst | pr_auc_lift | 43.5277 [-93.1075, 51.9033] | 0.562 |
| patchtst | roc_auc | -0.0033 [-0.0062, -0.0004] | 0.987 |
| patchtst | top_decile_gain | -0.0094 [-0.0290, 0.0072] | 0.892 |
| recency | pr_auc | -0.0853 [-0.2002, -0.0390] | 1.000 |
| recency | pr_auc_lift | -546.6729 [-1188.6465, -272.6582] | 1.000 |
| recency | roc_auc | -0.0261 [-0.0346, -0.0181] | 1.000 |
| recency | top_decile_gain | -0.0563 [-0.0894, -0.0301] | 1.000 |

PR-AUC divided by the subgroup's base rate (1.0x = random ranking), 95% CI. PR-AUC rises with prevalence, so compare subgroups with this table, not the one above.

| Model | all | active_5plus | recent_click | next_new_campaign |
|---|---|---|---|---|
| gbdt | 542.3x [289.8, 1187.8] | 99.7x [50.2, 132.7] | 18.1x [6.0, 27.3] | 11.7x [8.0, 16.0] |
| itransformer | 670.5x [331.5, 1393.9] | 130.9x [60.5, 206.8] | 21.2x [7.4, 28.7] | 11.5x [7.6, 16.0] |
| logistic | 424.5x [175.1, 737.2] | 89.9x [38.5, 163.1] | 12.4x [4.8, 16.7] | 10.3x [6.6, 15.1] |
| lstm | 485.5x [223.5, 881.7] | 92.1x [38.8, 158.9] | 16.1x [5.8, 23.1] | 11.5x [8.5, 16.6] |
| lu_kannan | 567.8x [241.4, 1013.9] | 113.9x [53.0, 177.5] | 17.8x [6.9, 26.1] | 11.3x [7.6, 16.0] |
| lu_kannan_uniform | 605.5x [266.8, 1243.4] | 117.0x [52.3, 185.4] | 18.4x [7.2, 27.9] | 11.5x [8.1, 16.2] |
| patchtst | 714.0x [304.1, 1391.9] | 139.4x [57.0, 223.6] | 23.4x [7.6, 33.4] | 11.5x [7.4, 15.8] |
| recency | 123.8x [40.7, 243.2] | 23.2x [8.1, 90.2] | 8.0x [3.7, 9.6] | 6.6x [3.0, 11.5] |

next_new_campaign uses the label window, so it is a descriptive slice, not a segment selectable in advance.
