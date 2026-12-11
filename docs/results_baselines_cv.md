# Baselines, 5-fold CV on the pool (1013 rows), seed 42

MLflow parent run: `ec22a8565fc340c99a6fba3e5d29c3b7` (experiment triagenet). Mean ± std over 5 folds. Test set NOT used.

## Triage

| model | macro_f1 | balanced_accuracy | triage_accuracy | critical_recall | critical_precision | critical_missed_as_normal (total, pool) | run |
|---|---|---|---|---|---|---|---|
| majority | 0.198 ± 0.001 | 0.333 ± 0.000 | 0.422 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 197 | 9e6ddcda |
| logreg | 0.592 ± 0.042 | 0.602 ± 0.045 | 0.607 ± 0.035 | 0.588 ± 0.128 | 0.452 ± 0.081 | 32 | 9483bbf5 |
| rf | 0.608 ± 0.050 | 0.609 ± 0.052 | 0.636 ± 0.035 | 0.481 ± 0.127 | 0.497 ± 0.092 | 43 | e63649a3 |

## Stay (ED length of stay, minutes)

| model | stay_mae_min | stay_rmse_min | stay_r2_log | MAE vs median | run |
|---|---|---|---|---|---|
| median_stay | 1478.1 ± 242.3 | 3670.1 ± 445.6 | -0.021 ± 0.025 | +0.0 % | ce46b05f |
| ridge | 1433.4 ± 226.2 | 3349.9 ± 449.5 | 0.338 ± 0.071 | +3.0 % | ddcc7fd1 |
| gb_reg | 1438.4 ± 217.6 | 3316.1 ± 432.1 | 0.316 ± 0.057 | +2.7 % | e841249e |
