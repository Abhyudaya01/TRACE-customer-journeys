# Baselines: retailrocket_w12h (12h windows)

Shards used: 4 | training negatives kept: 1% | seed 42

## chronological (test split)

Test positions: 3,361,078; base rate 0.0143%

| Conversion model | PR-AUC | ROC-AUC | Top-decile lift | Top-decile gain | BCE | ECE | F1 (val thr) |
|---|---|---|---|---|---|---|---|
| recency_frequency | 0.0322 | 0.9241 | 7.85 | 0.785 | – | – | – |
| logistic | 0.0705 | 0.9376 | 8.21 | 0.821 | 0.0010 | 0.0001 | 0.1801 |
| gbdt | 0.0889 | 0.9360 | 8.19 | 0.819 | 0.0010 | 0.0001 | 0.2393 |

| Campaign baseline | P@10 | R@10 | HitRate@1 | HitRate@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|---|
| popularity | 0.0268 | 0.1941 | 0.0997 | 0.2445 | 0.1505 | 0.1244 |
| repeat_last | 0.0852 | 0.6180 | 0.7073 | 0.8017 | 0.7333 | 0.7135 |
| user_history | 0.0890 | 0.6450 | 0.6886 | 0.8220 | 0.7376 | 0.7119 |

Campaign metrics use the 23,902 test positions whose next window has at least one campaign.

## user_disjoint (test split)

Test positions: 3,416,561; base rate 0.0156%

| Conversion model | PR-AUC | ROC-AUC | Top-decile lift | Top-decile gain | BCE | ECE | F1 (val thr) |
|---|---|---|---|---|---|---|---|
| recency_frequency | 0.0193 | 0.9012 | 7.41 | 0.741 | – | – | – |
| logistic | 0.0662 | 0.9143 | 7.64 | 0.764 | 0.0012 | 0.0001 | 0.1486 |
| gbdt | 0.0846 | 0.9185 | 7.60 | 0.760 | 0.0011 | 0.0000 | 0.1830 |

| Campaign baseline | P@10 | R@10 | HitRate@1 | HitRate@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|---|
| popularity | 0.0285 | 0.2005 | 0.0928 | 0.2589 | 0.1489 | 0.1187 |
| repeat_last | 0.0857 | 0.6026 | 0.7095 | 0.8030 | 0.7307 | 0.7101 |
| user_history | 0.0886 | 0.6236 | 0.6951 | 0.8200 | 0.7367 | 0.7119 |

Campaign metrics use the 26,423 test positions whose next window has at least one campaign.
