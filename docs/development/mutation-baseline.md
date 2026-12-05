# Mutation-testing baseline

Measured 2026-10-26 on commit `e770586` (branch roadmap/T01-ci-supply-chain), mutmut 3.8.0, Python 3.13, 4 cores.
Command: `python tools/mutation_sample.py --per-module 150 --seed 1` (about 3 hours). Raw result: [mutation-baseline.json](mutation-baseline.json).

Each module's mutants (lines reached by `tests/unit/core` only) were sampled at random, 150 per module, with seed 1. The score is killed / (killed + survived); the interval is the Wilson 95% interval of that sample proportion. A survivor is either a gap in the tests or an equivalent mutant (one that cannot change behaviour); the sample has not been triaged yet, so the scores are lower bounds on test strength.

| Module | Mutants | Sampled | Killed | Survived | Score | 95% CI |
|---|---|---|---|---|---|---|
| copula.py | 1397 | 150 | 118 | 32 | 0.79 | 0.71–0.84 |
| counts.py | 228 | 150 | 129 | 21 | 0.86 | 0.80–0.91 |
| evaluate.py | 3682 | 150 | 102 | 48 | 0.68 | 0.60–0.75 |
| posterior.py | 200 | 150 | 116 | 34 | 0.77 | 0.70–0.83 |
| relational.py | 3635 | 150 | 95 | 55 | 0.63 | 0.55–0.71 |

The copula and relational rows were re-measured on 2026-12-04 (branch claude/project-thread-o3u5sk-hygiene, `mutation.yml` dispatched with `modules: copula,relational`, same seed and sample size) after tests for their real-gap survivors were added (G15.5): copula 0.64 to 0.79, relational 0.59 to 0.63. Both modules had grown since the first measurement (copula from 1,305 to 1,397 mutants, relational.py to 3,635), so the same seed drew a different sample for each, and the score change mixes the new tests with the new sample; it is not a measure of the tests alone. Survivors left in the copula sample are mostly equivalent mutants (step-size tuning of the adaptive Metropolis sampler, a symmetrisation scale that the renormalisation removes, comparison boundaries of continuous draws) and dictionary keys of diagnostics that no caller reads. The other rows, and mutation-baseline.json, are from the first measurement; the re-measure's raw result is the run's `mutation` artifact.

## How to use it

- The weekly `mutation.yml` run reports the same table. A module whose score falls below the lower end of its interval here has lost test strength and needs a look.
- There is no blanket target (see CONTRIBUTING.md, coverage policy). Work on the survivors below, function by function, and add a test where a survivor is a real gap.
- After a deliberate improvement, re-measure with the same seed and replace this file in the same pull request.

## Surviving mutants by function

Show one with `mutmut show <name>`.

- **copula** (2026-12-04): `GaussianCopula.fit` 20, `GaussianCopula._fit_rank` 8, `chain_converged` 3, `nearest_corr` 1
- **counts**: `nb_loglik` 9, `count_model_evidence` 5, `choose_count_model` 3, `dp_logmarginal` 3, `poisson_loglik` 1
- **evaluate**: `scorecard` 12, `column_metrics` 6, `join_metrics` 5, `_canon_counts` 4, `assoc_metrics` 4, `evaluate` 3, `joined_view` 3, `_assoc` 2, `_assoc_fast` 2, `_collapse_rare` 2, `_col_table` 1, `_grand_anchor` 1, `_kish` 1, `determining_columns` 1, `discriminator_auc` 1
- **posterior**: `MeanRNG.gamma` 5, `MeanRNG.standard_gamma` 5, `MeanRNG.beta` 4, `MeanRNG.choice` 4, `MeanRNG._out` 3, `MeanRNG.chisquare` 3, `MeanRNG.normal` 3, `MeanRNG.dirichlet` 2, `RunCache.__init__` 2, `param_rng` 1, `run_streams` 1, `MeanRNG._shape` 1
- **relational** (2026-12-04): `OccRel.draw_params` 6, `Entity.attr_marginal_stats` 4, `RelationalModel.init` 3, `RelationalModel.fit` 3, `PairRel.marginal_stats` 3, `PairRel.draw_params` 3, `Entity.draw_attr_params` 3, `zoib_weights` 2, `sparse_dirichlet_draw` 2, `RelationalModel.update_z` 2, `RelationalModel.run` 2, `RelationalModel.merge` 2, `RelationalModel._merge_terms` 2, `RelationalModel._merge_gain` 2, and 16 functions with 1 each
