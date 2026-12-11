# Ablation + baselines, 5-fold CV on the pool (1013 rows), seed 42

MLflow parent run: `4d42da08b0354a0dbd4e691523485342` (experiment triagenet, stage ablation). Mean ± std over 5 folds. Fixed default hyper-parameters, NOT tuned. Test set NOT used. 'n/a' = metric does not apply to that variant.

## Triage

| model | macro_f1 | balanced_accuracy | triage_accuracy | critical_recall | critical_precision | critical_missed_as_normal (total, pool) | run |
|---|---|---|---|---|---|---|---|
| majority (baseline) | 0.198 ± 0.001 | 0.333 ± 0.000 | 0.422 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 197 | 9e6ddcda |
| logreg (baseline) | 0.592 ± 0.042 | 0.602 ± 0.045 | 0.607 ± 0.035 | 0.588 ± 0.128 | 0.452 ± 0.081 | 32 | 9483bbf5 |
| rf (baseline) | 0.608 ± 0.050 | 0.609 ± 0.052 | 0.636 ± 0.035 | 0.481 ± 0.127 | 0.497 ± 0.092 | 43 | e63649a3 |
| NN triage_only | 0.631 ± 0.029 | 0.631 ± 0.031 | 0.652 ± 0.021 | 0.532 ± 0.112 | 0.557 ± 0.064 | 35 | a1a05a55 |
| NN stay_only | n/a | n/a | n/a | n/a | n/a | n/a | 73053772 |
| NN multitask_default | 0.629 ± 0.030 | 0.628 ± 0.032 | 0.651 ± 0.021 | 0.522 ± 0.106 | 0.557 ± 0.064 | 33 | acd86b7c |

## Stay (ED length of stay, minutes)

| model | stay_mae_min | stay_rmse_min | stay_r2_log | MAE vs median | run |
|---|---|---|---|---|---|
| median_stay (baseline) | 1478.1 ± 242.3 | 3670.1 ± 445.6 | -0.021 ± 0.025 | +0.0 % | ce46b05f |
| ridge (baseline) | 1433.4 ± 226.2 | 3349.9 ± 449.5 | 0.338 ± 0.071 | +3.0 % | ddcc7fd1 |
| gb_reg (baseline) | 1438.4 ± 217.6 | 3316.1 ± 432.1 | 0.316 ± 0.057 | +2.7 % | e841249e |
| NN triage_only | n/a | n/a | n/a | n/a | a1a05a55 |
| NN stay_only | 1422.6 ± 209.8 | 3407.0 ± 381.6 | 0.330 ± 0.079 | +3.8 % | 73053772 |
| NN multitask_default | 1430.5 ± 217.9 | 3391.7 ± 432.0 | 0.321 ± 0.073 | +3.2 % | acd86b7c |

## Best epoch per fold (early stopping)

| variant | best epochs (fold 0..4) | median |
|---|---|---|
| triage_only | [22, 29, 21, 24, 15] | 22 |
| stay_only | [9, 25, 11, 7, 23] | 11 |
| multitask_default | [24, 29, 22, 24, 24] | 24 |
