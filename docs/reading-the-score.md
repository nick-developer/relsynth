# Reading the score and grade

Every relsynth report (`relsynth run`, `relsynth evaluate`, the Python API and the service) ends with
a score and a grade. This page explains how to read them; [metrics.md](metrics.md#score-and-grade-props-1930-1934)
has the formulas and Propositions 1930-1934 in the [proofs](proofs/relsynth-proofs.pdf) their
properties. The score summarises checks: it never changes a check, a limit or the synthetic data.

## What you see

```text
score: 99.3/100, grade A
  fidelity 97.3  utility 100  privacy 100  integrity 100
  Overall 99.3 (A) is the weighted geometric mean of fidelity 97.3, utility 100, privacy 100 and integrity 100, each weighted 0.25. No gate applied.
```

| Area | Question it answers | Checks |
|---|---|---|
| **Fidelity** | Do the tables look like the source? | distributions of every column, pairs of columns, joins, row counts per parent, trends |
| **Utility** | Does a model trained on synthetic data work on real data? | train-on-synthetic, test-on-real gaps |
| **Privacy** | Can someone learn about a real person from it? | copies and distances, membership, singling out, linkage and inference attacks |
| **Integrity** | Is the database valid? | keys, foreign keys, the spec's rules, unique keys, rows removed |

Each area is scored from 0 to 100. A check within its limit counts fully; a check beyond its limit
counts less the further it misses. Checks of the same kind (a *family*, such as every column-pair
check) are averaged first, so a family with hundreds of checks does not outweigh one with three.

The **overall score** is the geometric mean of the four areas, each weighted 0.25 by default. Unlike
a plain average, it cannot hide a weak area behind strong ones: excellent fidelity does not make up
for poor privacy. An area without checks (for example utility in the quick score of `relsynth run`)
is left out, and the sentence under the score says so.

| Grade | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Overall score | 90 or more | 80-89.9 | 70-79.9 | 60-69.9 | 50-59.9 | below 50 |

**Gates** cap the grade whatever the score: a failed privacy check caps it at **D**, a failed
integrity check at **C**, and a release whose privacy was not assessed at **C**. The sentence names
the gate that applied.

**Sensitivity.** The report recomputes the score with each area weighted 0.4 in turn (the others
0.2) and says whether the grade moves. A grade that moves sits near a band edge: read the areas.

## For data scientists

- Start with the **data scientist view** in the report: the families below 100 and the worst checks
  of each area, with the value, the limit and the check's score.
- The grade is a summary. A grade A can still hold a few failed checks in a large family (the
  quickstart's playlist links are 3 failed checks out of 110); the scorecard lists every failure, and
  `relsynth doctor` gives its cause and the spec change that fixes it.
- `relsynth run` prints a **quick score** from its own checks. Use `relsynth evaluate --quality` for
  the calibrated score: more checks, utility included, and limits calibrated on real data.
- Weights can be changed (`--score-weights fidelity=0.4,utility=0.2,privacy=0.2,integrity=0.2`, or
  `synthesis.evaluation.score` in the spec). The report always prints the weights it used; keep the
  defaults when you compare releases or share scores.

## For privacy officers

- Read the **privacy officer view**: every privacy check in plain words, with its result, limit and
  status (PASS, REVIEW, FAIL).
- A privacy score of 100 means no privacy check is beyond its limit. It does not mean every check
  returned PASS: a REVIEW (the limit lies inside the confidence interval) lowers the score only when
  its estimate is beyond the limit, and it never caps the grade. A REVIEW needs a named reviewer's
  sign-off in the privacy report.
- The quick score's privacy area has only the copy and distance checks and the quick membership
  check of `relsynth run`; the report says so. For a release decision run `relsynth privacy` (every
  attack, one page per release context) and pass its report to `relsynth evaluate --privacy-report`.
  The score is judged at one context, `internal` by default (`--score-context`).
- The grade does not replace the privacy report's verdict for a recipient: a release outside the
  organisation needs [differential privacy](dp.md) whatever its grade.

## In JSON

`--json` output and the report files carry the section under `score`: the area scores, the overall
score, the grade, the gate that applied, the weights, the sensitivity results and both views.
