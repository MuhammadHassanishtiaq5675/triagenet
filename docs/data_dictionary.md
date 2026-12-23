# Data dictionary — TriageNet

Source: Kaggle "Emergency Service Triage Application" (1267 rows, 24 columns), derived from Moon et al., PLoS ONE 2019;14(9):e0216972.
CSV format: separator `;`, encoding latin-1.

| Column | Role in our project | Codes / meaning |
|---|---|---|
| Group | Excluded in v1 (hospital id) | 1 = Local ED (688), 2 = Regional ED (579) |
| Sex | Input | 1 = Female (606), 2 = Male (661) |
| Age | Input | years (16+ present; paper methods included patients > 15 years) |
| Patients number per hour | Input | crowding at triage time |
| Arrival mode | Input | 1 Walking (79), 2 Public ambulance (266), 3 Private vehicle (753), 4 Private ambulance (155), 5/6/7 Other (14) |
| Injury | Input | 1 = No (1023), 2 = Yes (244) |
| Chief_complain | Excluded in v1 (free text) | free text |
| Mental | Input | 1 Alert (1187), 2 Verbal (39), 3 Pain (28), 4 Unresponsive (13) |
| Pain | Input | 1 = Yes (714), 0 = No (553), paper Table 1 se verified |
| NRS_pain | Input | 11-point numeric rating scale, patient khud batata hai; text junk wahan hai jahan dard nahi |
| SBP | Input | systolic blood pressure |
| DBP | Input | diastolic blood pressure |
| HR | Input | heart rate |
| RR | Input | respiratory rate |
| BT | Input | body temperature |
| Saturation | Input | oxygen saturation (%), many missing; values < 50 set to NaN (CL-03) |
| KTAS_RN | EXCLUDED (leakage) | nurse's own KTAS level |
| Diagnosis in ED | EXCLUDED (leakage) | known only after assessment |
| Disposition | EXCLUDED (leakage) | outcome after ED |
| KTAS_expert | TARGET 1 source | expert-panel KTAS 1-5 -> 3 classes |
| Error_group | EXCLUDED (leakage) | mistriage analysis label |
| Length of stay_min | TARGET 2 | ED length of stay in minutes; values > 100000 set to NaN (CL-01) |
| KTAS duration_min | EXCLUDED (leakage) | not known at triage time |
| mistriage | EXCLUDED (leakage) | derived from nurse vs expert |

Triage label mapping: KTAS 1-2 -> Critical (2), 3 -> Urgent (1), 4-5 -> Normal (0).

## Cleaning & Population Notes
- **CL-01:** `Length of stay_min > 100000` (impossible stay duration) is set to `NaN`; the row is retained so valid triage labels and vitals are preserved.
- **CL-02:** Age 16–17 present in dataset (paper methods included patients over 15 years old); rows retained.
- **CL-03:** `Saturation < 50` (physiologically implausible typing/sensor error) is set to `NaN`; the row is retained.
- **CL-04:** `Length of stay_min == 0` (17 rows) is retained as clinically plausible immediate departures/transfers and mathematically valid under `log1p`.