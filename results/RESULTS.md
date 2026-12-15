# Results (SIMULATED DATA)

All numbers come from simulated runs of a modelled rig. They are not field results.
Regenerate with `python scripts/generate_dataset.py && python scripts/train_evaluate.py`.

## Test split (100 unseen runs, random leaks 0.3-3 mm, random operation)

| metric | threshold baseline | calibrated-residual threshold | ML (gradient boosting) |
|---|---|---|---|
| leak runs | 72 | 72 | 72 |
| detected | 55 | 45 | 56 |
| precision (event) | 1.000 | 0.577 | 1.000 |
| precision 95% CI | [0.93, 1.00] | [0.47, 0.68] | [0.94, 1.00] |
| recall (event) | 0.764 | 0.625 | 0.778 |
| recall 95% CI | [0.65, 0.85] | [0.51, 0.73] | [0.67, 0.86] |
| F1 | 0.866 | 0.600 | 0.875 |
| false alarms | 0 | 33 | 0 |
| false alarms / pump-hour | 0.00 | 2.06 | 0.00 |
| runs with >=1 false alarm | 0 | 10 | 0 |
| median detection delay (s) | 4.8 | 7.0 | 5.0 |
| 90th pct detection delay (s) | 10.1 | 135.9 | 10.7 |
| smallest leak detected (mm) | 0.33 | 0.33 | 0.33 |

ML sample-level ROC AUC (ready samples): 0.910, average precision: 0.898

Tuned parameters: baseline {"q_rel": 0.005, "p2_psi": 0.2}; calibrated residual {"valve_psi": 2.5, "fric_psi": 0.5}; ML probability threshold 0.99

## Smallest detectable leak (sensitivity sweep, 20 unseen runs per size)

Defined as the smallest diameter at which recall >= 90% for that size and all larger sizes. This statistic is fragile: one run more or less at a single size can move it by a whole size step. Read it together with the per-size table and its intervals.

- **threshold baseline**: 2.00 mm (~10.5% of inflow, ~3.05 L/min); false alarms in sweep: 0 (0.00/pump-hour)
- **calibrated-residual threshold**: 1.50 mm (~4.7% of inflow, ~1.61 L/min); false alarms in sweep: 26 (1.01/pump-hour)
- **ML (gradient boosting)**: 0.75 mm (~1.4% of inflow, ~0.42 L/min); false alarms in sweep: 2 (0.08/pump-hour)

| diameter (mm) | leak % of inflow | threshold baseline recall | calibrated-residual threshold recall | ML (gradient boosting) recall | threshold baseline median delay (s) | calibrated-residual threshold median delay (s) | ML (gradient boosting) median delay (s) |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.2 | 0.05 [0.01-0.24] | 0.05 [0.01-0.24] | 0.00 [0.00-0.16] | 99.0 | 42.7 | n/a |
| 0.4 | 0.4 | 0.35 [0.18-0.57] | 0.10 [0.03-0.30] | 0.15 [0.05-0.36] | 18.1 | 95.5 | 13.9 |
| 0.5 | 0.7 | 0.65 [0.43-0.82] | 0.20 [0.08-0.42] | 0.65 [0.43-0.82] | 8.3 | 228.7 | 7.8 |
| 0.75 | 1.4 | 0.85 [0.64-0.95] | 0.45 [0.26-0.66] | 0.90 [0.70-0.97] | 5.7 | 70.2 | 5.5 |
| 1 | 2.1 | 0.95 [0.76-0.99] | 0.55 [0.34-0.74] | 0.95 [0.76-0.99] | 6.5 | 10.5 | 6.4 |
| 1.5 | 4.7 | 0.85 [0.64-0.95] | 0.90 [0.70-0.97] | 0.90 [0.70-0.97] | 4.7 | 8.5 | 4.7 |
| 2 | 10.5 | 0.90 [0.70-0.97] | 0.95 [0.76-0.99] | 1.00 [0.84-1.00] | 4.2 | 5.8 | 4.2 |
| 3 | 20.7 | 0.90 [0.70-0.97] | 1.00 [0.84-1.00] | 1.00 [0.84-1.00] | 3.8 | 4.6 | 3.8 |

Brackets: 95% Wilson interval. With 20 runs per size, differences of less than ~0.2 in recall between detectors are not statistically meaningful.

![recall vs size](recall_vs_size.png)
