## Score and grade

**96.8 / 100, grade A**

Overall 96.8 (A) is the weighted geometric mean of fidelity 99.4, utility 90, privacy 98 and integrity 100, each weighted 0.25. No gate applied.

| Area | Score | Weight used |
|---|---|---|
| fidelity | 99.4 | 0.25 |
| utility | 90 | 0.25 |
| privacy | 98 | 0.25 |
| integrity | 100 | 0.25 |

**How it is computed.** Each check scores 1 within its limit and less the further it is beyond it: s = L/T for distances and gaps, s = (L - 0.5)/(T - 0.5) for accuracies and AUCs centred on 0.5 (a detector or attacker at chance), s = T/L where higher is better, and 1 or 0 for identities (keys, rules, copies). An area's score is 100 times the mean, over its check families, of each family's mean check score. The overall score is the weighted geometric mean of the area scores. Grades: A >= 90, B >= 80, C >= 70, D >= 60, E >= 50, F below. Gates: a privacy check failed -> at most D, an integrity check failed -> at most C, privacy was not assessed -> at most C.

**Sensitivity.** With one area weighted 0.4 and the others 0.2: fidelity heavier -> 97.3 (A); utility heavier -> 95.4 (A); privacy heavier -> 97 (A); integrity heavier -> 97.4 (A). The grade does not move.

### Privacy officer view

Release context: internal.

| Check | Result | Limit | Status |
|---|---|---|---|
| Distance to closest record: synthetic rows are no closer to the training rows than to unseen real rows (a measurement, not a guarantee) (dcr_ratio) | 1.2495 | 0.5 | PASS |
| Exact copies: share of synthetic rows that repeat a real row (exact_match_rate) | 0.0 | 0.0353 | PASS |
| Membership: how well an attacker tells people in the training data from unseen people (0.5 = not at all) (domias auc) | 0.6702 | 0.65 | REVIEW |
| Membership: how well an attacker tells people in the training data from unseen people (0.5 = not at all) (closest_distance auc) | 0.5856 | 0.65 | REVIEW |

### Data scientist view

- **fidelity** (99.4): 33 check families, 26 at 100; below 100: pair_repeat_share_diff 90.2 (6 checks), fanout_zero_share_diff 95.2 (38 checks), fanout_dispersion_log_ratio 97 (38 checks), kway3_tvd_mean 98.5 (6 checks), association_max_diff 99.1 (28 checks), kway2_tvd_max 99.5 (7 checks), fanout_w1_rel 99.9 (38 checks)
  - worst: `fanout_dispersion_log_ratio:sensor_reading.sensor_id->sensor` value 22.110089 limit 0.25 score 0.0113
  - worst: `fanout_zero_share_diff:wide_profile.w034->ref_0` value 0.136364 limit 0.03 score 0.22
  - worst: `fanout_zero_share_diff:wide_profile.w039->ref_1` value 0.1 limit 0.03 score 0.3
  - worst: `pair_repeat_share_diff:fact_1: pairs (b1_id, b2_id)` value 0.1861 limit 0.0771 score 0.4143
  - worst: `fanout_zero_share_diff:wide_profile.w019->ref_0` value 0.045455 limit 0.03 score 0.66
- **utility** (90): 4 check families, 2 at 100; below 100: mt_trts_gap 80 (5 checks), mt_tstr_gap 80 (5 checks)
  - worst: `mt_trts_gap:project:started` value None limit 0.05 score 0.0
  - worst: `mt_tstr_gap:project:started` value None limit 0.05 score 0.0
- **integrity** (100): 3 check families, 3 at 100
