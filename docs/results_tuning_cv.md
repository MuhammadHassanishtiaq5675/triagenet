# Optuna tuning, 5-fold CV on the pool (1013 rows), seed 42

MLflow parent run: `fb0bd059487748e895c3463a35fbb99d` (experiment triagenet, stage tuning). Study `triagenet_mtl`: 22 COMPLETE, 28 PRUNED, 0 FAIL trials. Runtime of the last session: 10.1 min. Test set NOT used.

## Default vs tuned (mean ± std over 5 folds)

| metric | default (trial 0) | tuned (best trial) |
| --- | --- | --- |
| macro_f1 | 0.629 ± 0.030 | 0.637 ± 0.052 |
| critical_recall | 0.522 ± 0.106 | 0.547 ± 0.128 |
| triage_accuracy | 0.651 ± 0.021 | 0.656 ± 0.040 |
| stay_mae_min | 1430.5 ± 217.9 | 1438.7 ± 212.0 |
| critical_missed_as_normal (total over pool) | 33 | 32 |
| trial number | 0 | 5 |
| MLflow run | 511e316b | 5413f8b7 |

- Tuned minus default CV macro-F1: +0.0089.
- Fold std of the default config: 0.0299; the difference is smaller than one fold std.
- Trial 0 (default) minus M4 ablation multitask_default macro-F1: +0.000000 (should be about 0 if training is reproducible).

Caution: the best trial was chosen out of many on the SAME cross-validation folds, so its CV score is optimistically biased. Fold std is 0.03-0.05, so small gains are within noise. The unbiased number is the single test evaluation in M7.

## Reference rows (default config, not tuned)

| model | cv_macro_f1 | cv_critical_recall | run |
| --- | --- | --- | --- |
| logreg (baseline) | 0.592 ± 0.042 | 0.588 ± 0.128 | 9483bbf5 |
| rf (baseline) | 0.608 ± 0.050 | 0.481 ± 0.127 | e63649a3 |
| NN triage_only (default config) | 0.631 ± 0.029 | 0.532 ± 0.112 | a1a05a55 |
| NN multitask_default (M4 ablation) | 0.629 ± 0.030 | 0.522 ± 0.106 | acd86b7c |

## Top 10 trials by cv_macro_f1

| trial | cv_macro_f1 | critical_recall | stay_mae_min | epochs | lr | weight_decay | hidden_dim | n_layers | dropout | batch_size | lambda_stay | class_weight_power |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.637 ± 0.052 | 0.547 ± 0.128 | 1438.7 ± 212.0 | 8 | 0.00757 | 0.003796 | 64 | 1 | 0.16 | 64 | 0.259 | 0.28 |
| 48 | 0.634 ± 0.029 | 0.542 ± 0.091 | 1513.6 ± 180.1 | 9 | 0.00856 | 0.003781 | 64 | 1 | 0.09 | 64 | 0.170 | 0.48 |
| 46 | 0.631 ± 0.033 | 0.578 ± 0.120 | 1434.8 ± 213.7 | 12 | 0.00608 | 0.006025 | 64 | 1 | 0.11 | 64 | 0.064 | 0.64 |
| 38 | 0.631 ± 0.049 | 0.542 ± 0.121 | 1435.6 ± 221.1 | 8 | 0.00705 | 0.005477 | 64 | 1 | 0.12 | 64 | 0.155 | 0.36 |
| 40 | 0.630 ± 0.034 | 0.557 ± 0.100 | 1452.3 ± 203.5 | 12 | 0.00591 | 0.000673 | 64 | 1 | 0.10 | 64 | 0.132 | 0.48 |
| 25 | 0.629 ± 0.046 | 0.552 ± 0.104 | 1539.9 ± 228.4 | 8 | 0.00813 | 0.008101 | 64 | 1 | 0.26 | 64 | 0.065 | 0.54 |
| 0 | 0.629 ± 0.030 | 0.522 ± 0.106 | 1430.5 ± 217.9 | 24 | 0.00100 | 0.000100 | 64 | 2 | 0.20 | 32 | 1.000 | 0.50 |
| 30 | 0.628 ± 0.038 | 0.466 ± 0.111 | 1430.5 ± 222.3 | 18 | 0.00401 | 0.005477 | 64 | 1 | 0.10 | 64 | 0.242 | 0.18 |
| 49 | 0.625 ± 0.040 | 0.532 ± 0.101 | 1441.8 ± 217.0 | 8 | 0.00840 | 0.003182 | 64 | 1 | 0.12 | 64 | 0.388 | 0.28 |
| 11 | 0.621 ± 0.048 | 0.502 ± 0.110 | 1435.2 ± 217.3 | 11 | 0.00417 | 0.003169 | 64 | 1 | 0.25 | 32 | 0.450 | 0.34 |
