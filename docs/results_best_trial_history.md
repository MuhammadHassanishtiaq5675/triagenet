# Best trial 5: reproducibility check and fold-0 loss curves

- Source trial run: `5413f8b74d234ae2b22cf0b60fd05072`
- New parent run: `ccd3a95ba3e841e19acb27554184b91f`
- New child run (curves): `fdf03ab860834643b56faee7eb60ddef` (ok (27 epochs))
- Pool only, 5-fold CV, seed 42, test set NOT used

| metric | stored (Optuna trial) | reproduced now | diff | match |
|---|---|---|---|---|
| cv_macro_f1 | 0.6374847399243332 | 0.6374847399243332 | 0.0 | True |
| cv_critical_recall | 0.547051282051282 | 0.547051282051282 | 0.0 | True |
| cv_stay_mae_min | 1438.7015070162743 | 1438.7015070162743 | 0.0 | True |
| best_epoch_median | 8.0 | 8.0 | 0.0 | True |

![curves](best_trial_loss_curves.png)
