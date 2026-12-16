# Error analysis - FINAL TEST EVALUATION (single use)

MLflow run ID: `3dd0ed0efec045f081f66fc8fcad3bc0`

Misclassified patients of the model of record (worst error first). `row_position` is the row inside the evaluation set. The dataset is public and contains no names or IDs.

| row_position | true | predicted | p_normal | p_urgent | p_critical | Sex | Age | Patients number per hour | Arrival mode | Injury | Mental | Pain | NRS_pain | SBP | DBP | HR | RR | BT | Saturation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 41 | Critical | Normal | 0.95 | 0.014 | 0.036 | 1.0 | 78.0 | 6.0 | 2.0 | 1.0 | 1.0 | 1.0 | 2.0 | nan | nan | nan | 16.0 | 35.9 | nan |
| 56 | Critical | Normal | 0.759 | 0.128 | 0.112 | 1.0 | 35.0 | 7.0 | 3.0 | 1.0 | 1.0 | 1.0 | 3.0 | 100.0 | 70.0 | 83.0 | 20.0 | 37.0 | 97.0 |
| 73 | Critical | Normal | 0.619 | 0.248 | 0.133 | 1.0 | 62.0 | 3.0 | 3.0 | 1.0 | 1.0 | 1.0 | 3.0 | 150.0 | 90.0 | 100.0 | 20.0 | 37.4 | 98.0 |
| 78 | Critical | Normal | 0.866 | 0.056 | 0.078 | 2.0 | 68.0 | 5.0 | 3.0 | 1.0 | 1.0 | 1.0 | 3.0 | 140.0 | 98.0 | 96.0 | 20.0 | 36.0 | nan |
| 92 | Critical | Normal | 0.5 | 0.425 | 0.075 | 1.0 | 70.0 | 15.0 | 3.0 | 1.0 | 1.0 | 1.0 | 4.0 | 154.0 | 99.0 | 90.0 | 20.0 | 36.1 | nan |
| 183 | Critical | Normal | 0.673 | 0.28 | 0.046 | 1.0 | 39.0 | 4.0 | 3.0 | 1.0 | 1.0 | 0.0 | nan | 96.0 | 78.0 | 86.0 | 16.0 | 36.2 | nan |
| 192 | Critical | Normal | 0.808 | 0.14 | 0.052 | 1.0 | 53.0 | 5.0 | 3.0 | 2.0 | 1.0 | 0.0 | nan | 130.0 | 80.0 | 80.0 | 18.0 | 36.1 | 97.0 |
| 239 | Critical | Normal | 0.59 | 0.38 | 0.03 | 1.0 | 82.0 | 8.0 | 3.0 | 1.0 | 1.0 | 0.0 | nan | 127.0 | 62.0 | 79.0 | 16.0 | 36.0 | nan |
| 9 | Critical | Urgent | 0.3 | 0.477 | 0.223 | 2.0 | 59.0 | 3.0 | 3.0 | 1.0 | 1.0 | 1.0 | 3.0 | 156.0 | 97.0 | 126.0 | 22.0 | 38.0 | nan |
| 18 | Critical | Urgent | 0.061 | 0.777 | 0.162 | 2.0 | 32.0 | 9.0 | 1.0 | 1.0 | 1.0 | 1.0 | 5.0 | 122.0 | 73.0 | 109.0 | 20.0 | 39.8 | nan |
