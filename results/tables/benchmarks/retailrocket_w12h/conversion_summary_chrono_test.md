# Conversion PR-AUC with 95% user-bootstrap CI (chrono_test)

| Model | all (base rate 0.014%) | active_5plus (base rate 0.201%) | recent_click (base rate 1.149%) | next_new_campaign (base rate 3.786%) |
|---|---|---|---|---|
| gbdt | 0.0889 [0.0434, 0.1311] | 0.2394 [0.1270, 0.3186] | 0.2002 [0.1179, 0.3140] | 0.3960 [0.2950, 0.5520] |
| itransformer | 0.1126 [0.0566, 0.1600] | 0.3073 [0.2159, 0.4865] | 0.2122 [0.1349, 0.3304] | 0.4247 [0.2858, 0.5347] |
| logistic | 0.0705 [0.0367, 0.1077] | 0.2057 [0.1438, 0.3653] | 0.1127 [0.0700, 0.2377] | 0.3834 [0.2528, 0.5080] |
| lstm | 0.0908 [0.0501, 0.1298] | 0.2448 [0.1686, 0.4205] | 0.1758 [0.1112, 0.2779] | 0.4264 [0.2889, 0.5449] |
| lu_kannan | 0.0899 [0.0453, 0.1185] | 0.2468 [0.1630, 0.3909] | 0.1627 [0.1080, 0.2771] | 0.4120 [0.2709, 0.5275] |
| lu_kannan_uniform | 0.1062 [0.0475, 0.1468] | 0.3007 [0.1870, 0.4455] | 0.1850 [0.0873, 0.2879] | 0.4214 [0.2896, 0.5449] |
| patchtst | 0.1217 [0.0692, 0.1878] | 0.3386 [0.2662, 0.5822] | 0.2506 [0.1745, 0.4039] | 0.4058 [0.2533, 0.5111] |
| recency | 0.0322 [0.0135, 0.0607] | 0.0929 [0.0539, 0.1737] | 0.0900 [0.0602, 0.1850] | 0.2943 [0.1849, 0.4319] |

Paired difference vs itransformer (all positions):

| Model | Metric | Difference [95% CI] | Share of replicates not better |
|---|---|---|---|
| gbdt | pr_auc | -0.0237 [-0.0511, 0.0034] | 0.947 |
| gbdt | pr_auc_lift | -166.2917 [-368.8951, 27.6757] | 0.947 |
| gbdt | roc_auc | -0.0045 [-0.0092, -0.0006] | 0.988 |
| gbdt | top_decile_gain | -0.0062 [-0.0286, 0.0151] | 0.777 |
| logistic | pr_auc | -0.0422 [-0.0751, 0.0013] | 0.970 |
| logistic | pr_auc_lift | -295.3928 [-522.0747, 9.2880] | 0.970 |
| logistic | roc_auc | -0.0030 [-0.0077, 0.0016] | 0.913 |
| logistic | top_decile_gain | -0.0042 [-0.0295, 0.0213] | 0.727 |
| lstm | pr_auc | -0.0219 [-0.0432, 0.0079] | 0.880 |
| lstm | pr_auc_lift | -153.0616 [-296.4413, 57.0477] | 0.880 |
| lstm | roc_auc | -0.0020 [-0.0053, 0.0010] | 0.910 |
| lstm | top_decile_gain | 0.0000 [-0.0210, 0.0181] | 0.590 |
| lu_kannan | pr_auc | -0.0227 [-0.0560, -0.0007] | 0.979 |
| lu_kannan | pr_auc_lift | -159.1241 [-388.3071, -5.1944] | 0.979 |
| lu_kannan | roc_auc | -0.0037 [-0.0074, -0.0003] | 0.989 |
| lu_kannan | top_decile_gain | -0.0146 [-0.0392, 0.0042] | 0.953 |
| lu_kannan_uniform | pr_auc | -0.0064 [-0.0393, 0.0154] | 0.794 |
| lu_kannan_uniform | pr_auc_lift | -45.0115 [-283.2678, 106.2051] | 0.794 |
| lu_kannan_uniform | roc_auc | 0.0028 [-0.0001, 0.0059] | 0.032 |
| lu_kannan_uniform | top_decile_gain | 0.0188 [0.0000, 0.0370] | 0.031 |
| patchtst | pr_auc | 0.0090 [0.0004, 0.0449] | 0.024 |
| patchtst | pr_auc_lift | 63.2554 [2.7557, 308.0099] | 0.024 |
| patchtst | roc_auc | 0.0006 [-0.0026, 0.0034] | 0.398 |
| patchtst | top_decile_gain | 0.0042 [-0.0136, 0.0210] | 0.408 |
| recency | pr_auc | -0.0805 [-0.1210, -0.0231] | 1.000 |
| recency | pr_auc_lift | -563.4785 [-845.5541, -167.4397] | 1.000 |
| recency | roc_auc | -0.0164 [-0.0238, -0.0095] | 1.000 |
| recency | top_decile_gain | -0.0396 [-0.0692, -0.0134] | 1.000 |

PR-AUC divided by the subgroup's base rate (1.0x = random ranking), 95% CI. PR-AUC rises with prevalence, so compare subgroups with this table, not the one above.

| Model | all | active_5plus | recent_click | next_new_campaign |
|---|---|---|---|---|
| gbdt | 622.4x [321.1, 883.2] | 119.3x [73.0, 173.9] | 17.4x [11.3, 26.9] | 10.5x [8.8, 14.4] |
| itransformer | 788.7x [425.0, 1075.7] | 153.2x [123.4, 275.6] | 18.5x [13.0, 28.8] | 11.2x [8.5, 14.0] |
| logistic | 493.3x [272.5, 713.3] | 102.5x [78.3, 201.3] | 9.8x [6.6, 19.5] | 10.1x [7.8, 13.1] |
| lstm | 635.7x [374.5, 850.6] | 122.0x [94.4, 242.9] | 15.3x [11.0, 23.9] | 11.3x [8.5, 14.3] |
| lu_kannan | 629.6x [337.2, 772.8] | 123.0x [92.3, 226.3] | 14.2x [10.6, 22.8] | 10.9x [8.5, 13.8] |
| lu_kannan_uniform | 743.7x [355.1, 963.7] | 149.9x [108.3, 257.4] | 16.1x [8.6, 25.5] | 11.1x [8.5, 14.1] |
| patchtst | 852.0x [512.7, 1220.6] | 168.8x [153.8, 328.0] | 21.8x [16.9, 35.2] | 10.7x [7.7, 13.1] |
| recency | 225.2x [104.0, 410.4] | 46.3x [33.1, 96.8] | 7.8x [5.8, 16.2] | 7.8x [5.6, 10.9] |

next_new_campaign uses the label window, so it is a descriptive slice, not a segment selectable in advance.
