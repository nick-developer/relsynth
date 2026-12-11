## Score and grade

**99.7 / 100, grade A**

Overall 99.7 (A) is the weighted geometric mean of fidelity 99.5, utility 100, privacy 99.3 and integrity 100, each weighted 0.25. No gate applied.

| Area | Score | Weight used |
|---|---|---|
| fidelity | 99.5 | 0.25 |
| utility | 100 | 0.25 |
| privacy | 99.3 | 0.25 |
| integrity | 100 | 0.25 |

**How it is computed.** Each check scores 1 within its limit and less the further it is beyond it: s = L/T for distances and gaps, s = (L - 0.5)/(T - 0.5) for accuracies and AUCs centred on 0.5 (a detector or attacker at chance), s = T/L where higher is better, and 1 or 0 for identities (keys, rules, copies). An area's score is 100 times the mean, over its check families, of each family's mean check score. The overall score is the weighted geometric mean of the area scores. Grades: A >= 90, B >= 80, C >= 70, D >= 60, E >= 50, F below. Gates: a privacy check failed -> at most D, an integrity check failed -> at most C, privacy was not assessed -> at most C.

**Sensitivity.** With one area weighted 0.4 and the others 0.2: fidelity heavier -> 99.7 (A); utility heavier -> 99.8 (A); privacy heavier -> 99.6 (A); integrity heavier -> 99.8 (A). The grade does not move.

### Privacy officer view

Release context: internal.

| Check | Result | Limit | Status |
|---|---|---|---|
| Rare words copied from the real text (text_rare_token_leaks) | 0.0 | 0.0 | PASS |
| Rare phrases copied from the real text (text_rare_ngram_copies) | 0.0 | 0.0 | PASS |
| Whole rare texts copied from the real data (text_rare_exact_copies) | 0.0 | 0.0 | PASS |
| Rare words copied from the real text (text_rare_token_leaks) | 0.0 | 0.0 | PASS |
| Rare phrases copied from the real text (text_rare_ngram_copies) | 0.0 | 0.0 | PASS |
| Whole rare texts copied from the real data (text_rare_exact_copies) | 0.0 | 0.0 | PASS |
| Rare words copied from the real text (text_rare_token_leaks) | 0.0 | 0.0 | PASS |
| Rare phrases copied from the real text (text_rare_ngram_copies) | 0.0 | 0.0 | PASS |
| Whole rare texts copied from the real data (text_rare_exact_copies) | 0.0 | 0.0 | PASS |
| Rare words copied from the real text (text_rare_token_leaks) | 0.0 | 0.0 | PASS |
| Rare phrases copied from the real text (text_rare_ngram_copies) | 0.0 | 0.0 | PASS |
| Whole rare texts copied from the real data (text_rare_exact_copies) | 0.0 | 0.0 | PASS |
| Distance to closest record: synthetic rows are no closer to the training rows than to unseen real rows (a measurement, not a guarantee) (dcr_ratio) | 1.8585 | 0.5 | PASS |
| Exact copies: share of synthetic rows that repeat a real row (exact_match_rate) | 0.0 | 0.01 | PASS |
| Membership: how well an attacker tells people in the training data from unseen people (0.5 = not at all) (domias auc) | 0.5579 | 0.65 | REVIEW |
| Membership: how well an attacker tells people in the training data from unseen people (0.5 = not at all) (closest_distance auc) | 0.6632 | 0.65 | REVIEW |

### Data scientist view

- **fidelity** (99.5): 31 check families, 27 at 100; below 100: beta_recall_gap 93.6 (4 checks), fanout2_w1_rel 95.3 (9 checks), dda_accuracy 97.2 (6 checks), hop_trend_worst_gap 98.9 (10 checks)
  - worst: `fanout2_w1_rel:Invoice.CustomerId->Customer | InvoiceLine.InvoiceId->Invoice` value 0.258482 limit 0.15 score 0.5803
  - worst: `beta_recall_gap:Track` value 0.292686 limit 0.217882 score 0.7444
  - worst: `dda_accuracy:Customer:logistic` value 0.745763 limit 0.704991 score 0.8341
  - worst: `hop_trend_worst_gap:Customer.SupportRepId->Employee:1` value 0.79661 limit 0.707005 score 0.8875
- **utility** (100): 4 check families, 4 at 100
- **integrity** (100): 4 check families, 4 at 100
