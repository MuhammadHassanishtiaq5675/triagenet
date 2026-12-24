# TriageNet — Multi-Task ER Triage and Stay-Time Predictor

One PyTorch network reads triage-time patient data and predicts the triage level (Normal / Urgent / Critical) and the estimated emergency-department (ED) stay in minutes. It is tuned with Optuna, tracked with MLflow and deployed on Vercel.

**Live app:** https://triagenet.vercel.app

> **Educational prototype — not for real clinical use.** Trained on a small public dataset from two Korean emergency departments (KTAS), simplified to 3 levels.

![TriageNet web app](docs/app_screenshot.png)

## 1. Problem and motivation
Emergency departments must quickly decide who needs care first, and how long a patient will stay is hard to know in advance. This project explores whether the information available at triage can support both estimates. It is a learning exercise, not a clinical tool.

## 2. Dataset
- **Source:** [Emergency Service Triage Application (Kaggle)](https://www.kaggle.com/datasets/ilkeryildiz/emergency-service-triage-application), real data, no synthetic rows.
- **Content:** 1267 patients aged over 15, two Korean EDs, October 2016 to September 2017.
- **Original study:** Moon SH, Shim JL, Park KS, Park CS. *Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale.* PLoS ONE. 2019;14(9):e0216972. https://doi.org/10.1371/journal.pone.0216972
- **Licence:** Kaggle shows "Other (specified in description)", but the description gives no terms. The data keeps its original terms.
- **How to get it:** the unmodified file is in `data/raw/data.csv` (separator `;`, encoding latin-1). It can also be downloaded from the Kaggle link.

### Columns used (14 inputs)
Sex, Age, Patients number per hour, Arrival mode, Injury, Mental, Pain, NRS_pain, SBP, DBP, HR, RR, BT, Saturation.

Targets: `KTAS_expert` (expert panel, used as the reference) and `Length of stay_min`.

### Columns excluded
| Column | Why |
|---|---|
| KTAS_RN | The nurse's own triage decision (leakage) |
| Diagnosis in ED | Known only after assessment (leakage) |
| Disposition | Outcome of the visit (leakage) |
| Error_group, mistriage | Derived from comparing nurse and expert labels (leakage) |
| KTAS duration_min | Not known at triage (leakage) |
| Chief_complain | Free text, not used in version 1 |
| Group | Hospital identifier, not a patient property |

### Label mapping and class distribution
| KTAS | Class | Pool (80 %) | Test (20 %) | Total |
|---|---|---|---|---|
| 4, 5 | Normal (green) | 427 | 107 | 534 |
| 3 | Urgent (orange) | 389 | 98 | 487 |
| 1, 2 | Critical (red) | 197 | 49 | 246 |

Real triage systems use 5 levels. Merging them into 3 is a deliberate simplification.

### Cleaning rules
- Non-numeric text in numeric columns becomes missing.
- Length of stay above 100000 minutes becomes missing (the row is kept for triage).
- Saturation below 50 is treated as not measured.
- Ages 16 and 17 are kept. Stays of 0 minutes are kept.

## 3. Overview
```text
data.csv -> clean, remove leakage -> stratified split --> TEST 20 % (used once, at the end)
                                          |
                                      POOL 80 %
                                          |
                 baselines + ablation -> Optuna (50 trials x 5-fold CV) -> final training
                                          |                                    |
                                        MLflow                    artifacts/ (model.onnx, ...)
                                                                               |
                                                     React UI -> Python API on Vercel
```

## 4. Method
- **Preprocessing:** median imputation; missing-value flags for NRS_pain and Saturation; arrival codes 6 and 7 merged into "Other"; one-hot arrival mode; standard scaling. 20 model features. Fitted on training data only (inside each fold, then on the whole pool).
- **Stay target:** `log1p(minutes)`, then z-score; converted back to minutes and never negative.
- **Split:** stratified 80/20, seed 42, saved in `data/processed/split_indices.json`; 5-fold stratified CV inside the pool.
- **Model:** shared trunk (`Linear -> ReLU -> Dropout`) with a 3-class head and a 1-value stay head.
- **Loss:** cross-entropy with class weights + λ · Huber (stay).
- **Training:** AdamW with early stopping in CV. The final model is trained on the pool for 8 epochs (median best epoch).

### Optuna search
Objective: mean 5-fold CV macro-F1. TPE sampler (seed 42), MedianPruner, 50 trials (22 complete, 28 pruned).

| Hyper-parameter | Search range | Best (trial 5) |
|---|---|---|
| lr | 1e-4 to 1e-2 (log) | 0.00757 |
| weight_decay | 1e-6 to 1e-2 (log) | 0.00380 |
| hidden_dim | 32, 64, 128, 256 | 64 |
| n_layers | 1 to 3 | 1 |
| dropout | 0 to 0.5 | 0.163 |
| batch_size | 16, 32, 64 | 64 |
| lambda_stay | 0.05 to 5 (log) | 0.259 |
| class_weight_power | 0 to 1 | 0.281 |

![Optimisation history](docs/optuna_history.png)
![Parameter importance](docs/optuna_param_importance.png)

## 5. Results
### Cross-validation on the pool (mean ± std, 5 folds)
| Model | macro-F1 | Critical recall | Stay MAE (min) |
|---|---|---|---|
| Majority class | 0.198 ± 0.001 | 0.000 ± 0.000 | n/a |
| Logistic regression | 0.592 ± 0.042 | 0.588 ± 0.128 | n/a |
| Random forest | 0.608 ± 0.050 | 0.481 ± 0.127 | n/a |
| Median stay | n/a | n/a | 1478.1 ± 242.3 |
| Ridge | n/a | n/a | 1433.4 ± 226.2 |
| Gradient boosting | n/a | n/a | 1438.4 ± 217.6 |
| NN triage-only | 0.631 ± 0.029 | 0.532 ± 0.112 | n/a |
| NN stay-only | n/a | n/a | 1422.6 ± 209.8 |
| NN multi-task (default) | 0.629 ± 0.030 | 0.522 ± 0.106 | 1430.5 ± 217.9 |
| **NN multi-task (tuned)** | 0.637 ± 0.052 | 0.547 ± 0.128 | 1438.7 ± 212.0 |

### Test set (254 rows, 49 Critical, evaluated once)
| Model | Accuracy | macro-F1 | Critical recall | Critical → Normal | Stay MAE (min) |
|---|---|---|---|---|---|
| **NN multi-task (tuned)** | 0.626 | 0.617 | 0.592 | 8 | 1615.3 |
| NN triage-only | 0.634 | 0.622 | 0.592 | 10 | n/a |
| NN stay-only | n/a | n/a | n/a | n/a | 1619.6 |
| NN multi-task (default) | 0.610 | 0.606 | 0.612 | 7 | 1618.4 |
| Logistic regression | 0.587 | 0.574 | 0.551 | 11 | n/a |
| Random forest | 0.575 | 0.559 | 0.469 | 7 | n/a |
| Majority class | 0.421 | 0.198 | 0.000 | 49 | n/a |
| Median stay | n/a | n/a | n/a | n/a | 1659.6 |
| Ridge | n/a | n/a | n/a | n/a | 1640.1 |
| Gradient boosting | n/a | n/a | n/a | n/a | 1635.1 |

MLflow run: `3dd0ed0efec045f081f66fc8fcad3bc0`. Bootstrap 95 % interval of macro-F1: 0.556 to 0.677.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.716 | 0.636 | 0.673 | 107 |
| Urgent | 0.579 | 0.633 | 0.605 | 98 |
| Critical | 0.558 | 0.592 | 0.574 | 49 |

![Confusion matrix](docs/confusion_matrix.png)
![Predicted and true stay](docs/stay_pred_vs_true.png)

### Honest discussion
- The tuned network scores slightly higher than the simple baselines, but the gap is within the noise of this small test set. It is not a clear win.
- Multi-task learning did **not** beat single-task: the triage-only network scored a little higher on the test set.
- Tuning added +0.0089 CV macro-F1, less than one fold standard deviation.
- **8 of 49 Critical patients were predicted Normal.** This alone makes the model unsafe for real use. Examples are in [`docs/error_analysis.md`](docs/error_analysis.md).
- Stay MAE is only 2.7 % lower than always predicting the median, and the error is more than a day (about 1615 minutes).

## 6. Web app
React (Vite) front end and Python serverless functions on Vercel. The model is served with ONNX Runtime, so PyTorch is not needed online.

- Routes: `POST /api/predict`, `GET /api/info`, `GET /api/health`.
- Values outside the training range give a warning. Invalid input (empty, text, negative, age below 16, unknown code) is rejected.
- SpO₂ can be marked "not measured".
- The example buttons use made-up values, not real patients.
- The app does not store or log patient inputs.

Run locally (no Node needed, the built site is in `public/`):
```powershell
pip install -r requirements.txt
python -m src.local_server
```
Open http://127.0.0.1:8000. To change the UI: `cd web`, `npm ci`, `npm run build`.

## 7. Experiment tracking
MLflow uses a local SQLite store, experiment `triagenet`, with parent runs `baselines`, `ablation`, `optuna_study` (50 nested trials), `best_trial_history` and `final_model`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
`mlflow.db` is not in the repository because it stores absolute file paths. A fresh clone therefore starts with an empty store; run the stages below to create your own runs. The original results are recorded in `docs/`.

![Training curves of the best trial](docs/best_trial_loss_curves.png)

## 8. How to reproduce
Requires Python 3.13. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/MuhammadHassanishtiaq5675/triagenet
cd triagenet
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-train.txt
python -m pytest tests -q
```

| Stage | Command |
|---|---|
| Baselines | `python -m src.run_baselines` |
| Ablation | `python -m src.ablation` |
| Tuning (short trial run in a temporary folder) | `python -m src.tune --dry-run --trials 3` |
| Final training reproducibility (pool only) | `python -m src.final_train --repro-check` |
| Check the ONNX export | `python -m pytest tests/test_export_onnx.py -q` |

Notes:
- The baseline and ablation commands rewrite files in `docs/`. Use `git restore docs` to undo this.
- The data split is already saved; do not regenerate it.
- The 50-trial study is stored in `optuna.db`.
- The test set was used once. `artifacts/test_eval_lock.json` blocks a second evaluation.

## 9. Repository structure
```text
api/         serverless functions
artifacts/   model files, preprocessor, schema, model info
configs/     default.yaml
data/        raw CSV and saved split
docs/        result tables and figures
notebooks/   01_eda.ipynb
public/      built web app
src/         data, preprocessing, model, training, tuning, evaluation, inference
tests/       automated tests
web/         React source
```

## 10. Limitations and ethics
- Small dataset from two hospitals in one country; records come from only 20 sampled days.
- There is no date column, so patients from the same day can be in both pool and test.
- 3-level simplification of a 5-level scale.
- Chief complaint is not used.
- Stay time depends on things unknown at triage (tests, beds, disposition).
- No fairness audit and no clinical validation.
- **Not for clinical use.** A wrong "Normal" result could delay care for a critical patient.

## 11. Team and contributions
| Member | Roll number | Files committed (git history) |
|---|---|---|
| Muhammad Hassan Ishtiaq | 2025-AI-288 | Data, preprocessing, CV, training, tuning, final evaluation, inference, API |
| Muhammad Zainul Abadieen | 2025-AI-298 | Model, baselines, final fit, search space, validation, EDA |
| Muhammad Ali Shakeel | 2025-AI-292 | Losses, evaluation, reports, ONNX export, styling |
| Zain Haider | 2025-AI-302 | Tracking, utilities, export, React app, local server |

AI assistants were used during development.

## 12. References
- [Kaggle dataset](https://www.kaggle.com/datasets/ilkeryildiz/emergency-service-triage-application) and [original study](https://doi.org/10.1371/journal.pone.0216972)
- [PyTorch](https://pytorch.org), [scikit-learn](https://scikit-learn.org), [Optuna](https://optuna.org), [MLflow](https://mlflow.org)
- [ONNX Runtime](https://onnxruntime.ai), [React](https://react.dev), [Vercel](https://vercel.com/docs)

## 13. Licence
No licence file has been added for the code. The dataset keeps its own original terms (see section 2).
