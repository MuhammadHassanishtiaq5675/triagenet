# Storage report (MLflow / Optuna)

| file / folder | size MB |
|---|---|
| mlflow.db | 1.879 |
| mlartifacts | 0.466 |
| optuna.db | 0.238 |
| **total** | **2.584** |

- Limit from master 11.4: 50.0 MB
- Artifact locations stored in mlflow.db: 64, of which absolute (machine-specific): 64
- Example absolute path (local only, do not publish): `(hidden)`
- Portable: False

**Advice:** Size is small BUT stored artifact paths are machine-specific (absolute): do NOT commit mlflow.db; commit docs/ screenshots + exported tables only (proposal P6-5).

The final decision is made by the user.
