## Score and grade

**95.7 / 100, grade A**

Overall 95.7 (A) is the weighted geometric mean of fidelity 87.7, utility 100 and privacy 100, each weighted 0.33. Integrity had no checks and is left out; the other weights are rescaled to sum to 1. No gate applied.

| Area | Score | Weight used |
|---|---|---|
| fidelity | 87.7 | 0.333 |
| utility | 100 | 0.333 |
| privacy | 100 | 0.333 |
| integrity | n/a | 0 |

**How it is computed.** Each check scores 1 within its limit and less the further it is beyond it: s = L/T for distances and gaps, s = (L - 0.5)/(T - 0.5) for accuracies and AUCs centred on 0.5 (a detector or attacker at chance), s = T/L where higher is better, and 1 or 0 for identities (keys, rules, copies). An area's score is 100 times the mean, over its check families, of each family's mean check score. The overall score is the weighted geometric mean of the area scores. Grades: A >= 90, B >= 80, C >= 70, D >= 60, E >= 50, F below. Gates: a privacy check failed -> at most D, an integrity check failed -> at most C, privacy was not assessed -> at most C.

**Sensitivity.** With one area weighted 0.4 and the others 0.2: fidelity heavier -> 93.6 (A); utility heavier -> 96.8 (A); privacy heavier -> 96.8 (A); integrity heavier -> 95.7 (A). The grade does not move.

### Privacy officer view

Release context: internal.

| Check | Result | Limit | Status |
|---|---|---|---|
| Distance to closest record: synthetic rows are no closer to the training rows than to unseen real rows (a measurement, not a guarantee) (dcr_ratio) | 2.2264 | 0.5 | PASS |
| Exact copies: share of synthetic rows that repeat a real row (exact_match_rate) | 0.0 | 0.01 | PASS |
| Membership: how well an attacker tells people in the training data from unseen people (0.5 = not at all) (domias auc) | 0.5246 | 0.65 | PASS |
| Membership: share of training people caught when only 1% of unseen people are wrongly accused (domias tpr_at_fpr_0.01) | 0.012 | 0.1 | PASS |
| Membership: how well an attacker tells people in the training data from unseen people (0.5 = not at all) (closest_distance auc) | 0.5242 | 0.65 | PASS |
| Membership: share of training people caught when only 1% of unseen people are wrongly accused (closest_distance tpr_at_fpr_0.01) | 0.008 | 0.1 | PASS |

### Data scientist view

- **fidelity** (87.7): 13 check families, 8 at 100; below 100: association_max_diff 38.2 (1 checks), kway2_tvd_max 55 (1 checks), kway3_tvd_mean 72.4 (1 checks), beta_recall_gap 76.7 (1 checks), w1_raw_sd 97.3 (5 checks)
  - worst: `association_max_diff:adult` value 0.3927 limit 0.15 score 0.382
  - worst: `kway2_tvd_max:adult` value 0.27285 limit 0.15 score 0.5498
  - worst: `kway3_tvd_mean:adult` value 0.110557 limit 0.08 score 0.7236
  - worst: `beta_recall_gap:adult` value 0.1407 limit 0.107971 score 0.7674
  - worst: `w1_raw_sd:adult:fnlwgt` value 0.057945 limit 0.05 score 0.8629
- **utility** (100): 2 check families, 2 at 100
- **integrity**: no checks
