# Privacy risk measurement

`relsynth privacy` attacks a synthetic release the way a recipient could, person by person, and writes a privacy report with one page per release context (internal, partner, public). A data protection officer can read the pages without the annex; the annex and the JSON file hold the technical results.

For the people who approve a release, the assurance case, the regulation mapping and a DPIA template are in [docs/assurance](assurance/README.md).

```bash
relsynth privacy spec.yaml --config privacy.yaml --out privacy_report --cache .relsynth-cache --jobs 4
relsynth privacy spec.yaml --config privacy.yaml --context internal --fail-on review   # CI gate: exit 1
```

```python
import relsynth as rs
rep = rs.privacy.assess("spec.yaml", "privacy.yaml")
rs.privacy.write_report(rep, "privacy_report")        # privacy_report.json, .md, .html
rep["contexts"]["internal"]["verdict"]                # 'pass' | 'review' | 'fail' | 'blocked'
rs.privacy.reference("privacy_report/privacy_report.json")   # embedded by the quality report: schema, sha256, verdicts
```

The report never shows a real key. People are named by keyed hashes (`P-3f2a…`, HMAC-SHA256 of the key) under a secret 256-bit salt that is not the split seed: the seed is in the report, so it must not unlock the labels. `relsynth privacy` writes the salt to `privacy_report/privacy_salt.key` (owner-only), or reuses `--salt-file` so labels stay stable between runs; the report carries only the salt's id. In the API, `assess(..., salt=...)` takes it and `rep["_salt"]` returns it; neither the JSON nor the pages ever contain it. Keep the salt apart from the report.

## The quick check in every `relsynth run`

`relsynth run` (and `relsynth.run`) ends with a quick membership check and prints one line:

```
privacy check: PASS - membership DOMIAS AUC 0.520 [0.494, 0.545], distance AUC 0.524 [0.499, 0.549] vs limit 0.65 (internal), proxy fitted on 1000 of 104990 people in Customer, 37.6 s
```

The written release was fitted on every person, so it has nobody unseen to compare with. The check samples up to `synthesis.evaluation.privacy_check_people` people (3000) of the privacy unit, fits the same generator with the same settings on a third of them (the members), and asks whether two attacks tell those members from a third the proxy never saw, using the last third as the attacker's population data:

- **DOMIAS** (van Breugel et al. 2023): the synthetic density over the population density at the person;
- **closest distance**: the Gower distance from the person to the closest population person over the distance to the closest synthetic profile. It catches copied people that a kernel density smooths away (on one table of 1000 people, a release that copied every member gave DOMIAS AUC 0.63 and this attack 1.00, means over 10 seeds; 20% copies fail through its TPR at FPR 1%).

Each attack's AUC and its TPR at FPR 1% are judged like the internal context of the full report (limits 0.65 and 0.10, on the upper end of the 95% interval): `pass`, `review` (the limit lies inside the interval) or `fail`. When one attack cannot run (DOMIAS needs profiles that vary), the verdict covers the other one only; the result names the missing attack under `incomplete` and the printed line says so. Under a release that ignores who is a member, a false `fail` is rare (Prop. 1740, check C1740), and the check never changes the synthetic files: it runs after every file is written, on its own seeded random stream (Prop. 1741, check C1741; the CI job `identity` compares the files byte for byte).

The proxy keeps only the unit, the tables it owns and the tables those reach through foreign keys or name in their settings (lookups); other tables are not fitted. The result goes into the diagnostics bundle (`privacy_check`) and the `--json` output; it does not change the exit code or the scorecard.

| Status | Meaning |
|---|---|
| `pass`, `review`, `fail` | as above; for `review` and `fail` run `relsynth privacy` for the full assessment |
| `skipped` | no privacy unit was found (name one in `privacy.yaml` for `relsynth privacy`), fewer than 50 people, or the unit's tables were fitted from in-database statistics and a sample (pushdown), which does not hold every row of a person |
| `error` | the proxy could not be fitted; the bundle names the exception type (never its message, which could hold a credential) and the run is unaffected |

Runs in differential privacy mode (`--dp`, `--epsilon`) have no quick check: their guarantee is the DP statement, and `relsynth privacy` audits it.

Turn it off with `relsynth run --no-privacy-check`, `rs.run(..., privacy_check=False)` or `synthesis.evaluation.privacy_check: false`. It costs about one fit of a third of the sampled people plus the shared tables they reach, measured with `bench/specs` on 4 cores: Chinook 4 s, Berka 22 s, ACS 33 s and Contoso V2 100k 38 s, where its shared tables (100k currency rates among them) dominate the fit; `benchmarks/privacy/quick_check_evidence.py` reproduces the numbers.

This is a smoke test, not an assessment: two attacks, the internal context only, a proxy fitted on fewer people than the release. It never replaces `relsynth privacy` (every criterion, shadow models, every context), and a release outside the organisation still needs differential privacy.

## What is measured

| EDPB 02/2026 criterion | Question | Attack | Result |
|---|---|---|---|
| No record isolation (sec. 3.4.1) | Can someone single out a real person? | Singling-out queries built from the synthetic data, univariate and multivariate (Giomi et al. 2023) | Risk: share of successful queries on training people above unseen people |
| No linkage (sec. 3.4.2) | Can someone connect two records about one person? | Nearest-neighbour linkage of two partial records through the synthetic data (Giomi et al. 2023) | Risk, as above |
| No inference (sec. 3.4.3) | Can someone learn a person's attribute? | Nearest-neighbour inference (Giomi et al. 2023), and attribute inference against an attacker that sees only population data (para. 67: an inference counts only when population data would not give it) | Risk; specific leakage = advantage on members minus advantage on non-members |
| Membership | Can someone tell that a person's data was used? | Shadow modelling with TAPAS-style features (Stadler et al. 2022; Houssiau et al. 2022), a LiRA-style likelihood ratio (Carlini et al. 2022), DOMIAS (van Breugel et al. 2023) | AUC and TPR at FPR 10%, 1%, 0.1%, with exact intervals |

Every number has a confidence interval (95% by default). Membership attacks are run on the most exposed people, chosen by the Meeus et al. (2023) outlier score, and on as many random people. The ten people most at risk are listed with their attack AUC and whether they were singled out, linked or had a secret guessed (EDPB para. 87: an attack that works on one person is enough).

### People, not rows

The **privacy unit** is the table that holds the people (`unit`, detected when omitted: the person table that owns the most tables). Every table that reaches it through foreign keys belongs to it, composite keys included (the IR's trace, `relsynth ir trace`): a customer's invoices and invoice lines are attacked together with the customer. A row that reaches the unit along several paths belongs to every person those paths reach (Prop. 1700). The attacks run on one profile row per person: the person's attributes, the attributes of their parents (store, region), and per owned table the number of rows and the mean or most frequent value of each attribute, including those of the rows' parents (the genre of the tracks bought). Profiles hold no key values, because synthetic keys are new labels. Chains stop at other person tables: a customer's sales representative does not own the customer.

### How the release is tested

The people are split at random into **training** (40%), **control** (40%) and **reference** (20%). The release is fitted on the training people only. Control people are not in the training data (people who share a row, which a row reached along two paths can make, are kept on the same side of the split; if such groups join almost everyone, the split falls back to a plain cut, the rows a control person shares with training people are then in the training data, and the report warns and judges every context at least review): the attacks' success on them is what the synthetic data teaches about anyone, and only the excess on training people is a risk to them. Reference people are the attacker's population data. Training and control have the same size so the record-isolation rates are exactly comparable (Prop. 601; when shared-row groups leave control smaller, the attack evaluates a random subset of training people of the control's size); Anonymeter's fitted size correction showed risks of 0.10–0.14 under the null in our checks.

## Release contexts

A context describes the recipient (CJEU, EDPS v SRB, C-413/23 P; EDPB 02/2026 paras. 7, 11, 29–35). It sets what the attacker is assumed to know and the limits. It never assumes a less motivated attacker (para. 31).

| Context | Recipient | Attacker knows | DP |
|---|---|---|---|
| internal | Staff, for development and testing | The quasi-identifiers | Not required |
| partner | A named organisation under contract | Everything except the guessed attribute, and population data | **Required** |
| public | Anyone | Same as partner | **Required** |

Each check compares the **upper** confidence bound with the limit (safety margin, para. 88): *pass* when it is below, *fail* when even the lower bound is above, *review* otherwise. Contexts outside the organisation are **blocked** unless the release carries a differential-privacy guarantee: the organisation decided that DP is required for every external release, with ε set by the organisation (there is no built-in ε). The empirical results are still shown for those contexts, for information.

The default limits are relsynth's suggestions, not legal standards. Set your own:

| Limit | internal | partner | public |
|---|---|---|---|
| `risk` (record isolation, linkage, inference) | 0.10 | 0.05 | 0.02 |
| `attribute_leakage` | 0.05 | 0.03 | 0.02 |
| `mia_auc` | 0.65 | 0.60 | 0.55 |
| `mia_tpr_at_fpr_0.01` | 0.10 | 0.05 | 0.02 |
| `record_auc` (most exposed person) | 0.85 | 0.75 | 0.65 |

Defaults decided on 2026-10-27:

- **A *review* needs a sign-off.** A named person (the DPO) signs off a *review* with `relsynth privacy ... --signed-off-by "Name, DPO"`; the report records the name. Until then `--context X --fail-on fail` counts the review as a fail. Set `sign_off: false` on a context to turn this off.
- **The most exposed person** (`per_person`). One person's membership interval is about ±0.3 wide at 32 test shadows. In *internal* (`per_person: info`) that check is shown as INFO and the AUC pooled over the ten most exposed people gates instead. In *partner* and *public* (`per_person: gate`) it gates, and relsynth runs `n_test_gated` (128) test shadows, about ±0.15, whenever such a context can pass (with DP); without DP those contexts are blocked anyway and the default 32 are used.
- **Small person tables.** With fewer than `small_population` (1000) people in the unit, the report warns, and every context outside the organisation fails without DP (check `small_population`).

When the release carries a DP guarantee (`release.dp: {epsilon, delta}`), the page also shows the largest TPR any attack can reach at FPR 1% (Kairouz et al. 2015; Prop. 603). With `cumulative_epsilon` (and `cumulative_delta`), the budget spent by all releases from the same domain so far, it also shows the bound for all of them together, since releases about the same people compose.

## privacy.yaml

Every key is optional.

```yaml
unit: Customer                       # the people; detected when omitted
sensitive: [Invoice.Total.mean, InvoiceLine.Track.Genre.Name.mode]   # profile columns
quasi_identifiers: [City, State, Country]   # default: the unit table's own attributes
split: {control: 0.4, reference: 0.2, seed: 0, max_people: 20000}
confidence: 0.95
attacks:
  record_isolation: {modes: [univariate, multivariate], n_attacks: 500, n_cols: 3}
  linkage: {n_attacks: 500, n_neighbors: 1, aux_cols: null}    # default: own attributes vs behaviour
  inference: {n_attacks: 2000}
  attribute_inference: {max_rows: 20000}                      # false to skip
  membership:
    domias: true
    shadow: {enabled: true, n_train: 32, n_test: 32, n_test_gated: 128, shadow_size: 1000,
             targets_vulnerable: 10, targets_random: 10, n_jobs: auto}
small_population: 1000                # below: warning, and external contexts fail without DP
contexts:
  internal: {per_person: info, sign_off: true, thresholds: {risk: 0.10, attribute_leakage: 0.05, mia_auc: 0.65, mia_tpr_at_fpr_0.01: 0.10, record_auc: 0.85}}
  regulator:                          # your own context
    description: Supervisory authority
    external: true
    attacker_knows: all
    per_person: gate                  # default for your own contexts
    thresholds: {risk: 0.02, attribute_leakage: 0.02, mia_auc: 0.55, mia_tpr_at_fpr_0.01: 0.02, record_auc: 0.65}
release: {dp: null}                   # {epsilon: 1.0, delta: 1.0e-6, cumulative_epsilon: 3.0, unit: Customer}, filled by the DP engine
cache: .relsynth-cache/privacy        # shadow fits are kept here and reused
```

Profile column names are `Column` for the unit table, `Parent.Column` for its parents, and `Table.Column.mean`, `Table.Column.mode`, `Table.n_rows` for owned tables (`Table.Parent.Column.mode` for their parents; `Key:Parent` when a table reaches the same parent through several keys). `relsynth privacy` lists the columns in the JSON report (`profile_columns`).

## Cost

Shadow modelling fits the generator `n_train + n_test` times (64 by default) on about `shadow_size` people each. One set of fits serves every target (Prop. 602). Fits run in parallel, on every CPU the process may use by default (`n_jobs: auto` follows `synthesis.workers`; set a number with `--jobs`; the report does not depend on it; forked workers are used on Linux only, so on Windows and macOS the fits run one after the other), and are cached with `--cache`, so a second run with the same settings costs only the attacks. Measured on 4 cores (`benchmarks/privacy`, see `roadmap/reports/T06.md`): Adult (48,790 people) 5 minutes in total, of which shadow fits 3 minutes. Use `--no-shadow` for a quick run without generator-level membership inference.

## Relation to the existing guards

The scorecard's distance-to-closest-record ratio and exact-match rate stay in every run (`relsynth run`) for continuity, but they are **not a privacy check**: calibration showed the distance guard misses even 20% copied records, which DOMIAS catches at 5%. The privacy report lists them in the annex and no verdict depends on them. `benchmarks/privacy/calibrate_guards.py` measures which leaks each one detects: see the T06 report for the numbers. The text model's memorisation guards (vocabulary k-anonymity, no rare n-gram copies) are unchanged.

## Small dimensions

A small dimension, such as a product list of a few hundred rows, is fitted by latent segments of a few dozen rows each. AdventureWorks `DimProduct` (606 rows) gets 24 segments of 6 to 49 rows. Each segment's marginals then follow its own few rows closely, and synthetic rows land closer to real rows than real rows sit to each other: the scorecard's `dcr_ratio` for `DimProduct` was 0.40 to 0.65 at the 2.1 defaults, against a limit of 0.5 (gap plan G3, [docs/research/small-dimensions.md](research/small-dimensions.md)). Three settings and a guard deal with this (Props. 1720-1726 in `docs/proofs/sec_g3_smalldims.tex`).

**`marginals.segment_prior_rows`** (default `0`, off: the 2.1 output) is the weight, in rows, of a prior marginal in each segment's marginal: a segment of `n` rows keeps the share `n / (n + a)` of its own distribution and takes the rest from the prior (Prop. 1720; for a continuous column `n` counts the segment's non-null values, at most `marginals.max_obs`). With `auto` the weight is estimated for each column and each level of the hierarchy from the segments themselves (empirical Bayes, Prop. 1725, `relsynth/shrinkage.py`): if segment laws are drawn from a Dirichlet process around the parent law with concentration `a`, two rows of one segment fall on the same side of any threshold with correlation `1 / (a + 1)`, so the intra-class correlation of threshold indicators (the nested one-way analysis of variance, as in Weir and Cockerham 1984) gives `a = (1 - ρ) / ρ`, the Bühlmann credibility constant. Where segments really differ (a product's price decides which facts sell it) the estimate is small and segments keep their own laws; where they do not, they are pooled. A number fixes the weight instead (the 2.2 behaviour); `0` with no floor gives the 2.1 output.

Shrinkage is off by default and is turned on table by table in the spec, because what it costs depends on the schema: on Contoso the estimate for product prices is 23 to 31 rows, and the fact tables, which copy the product's price and buy a few products often, then miss their price distributions (Wasserstein on normal scores 0.07 to 0.08 against a limit of 0.05; 0.024 to 0.035 without shrinkage), while with a fixed 20 rows the weekly benchmark also lost date joins on MIMIC-IV and joins on Stack Exchange. Turn it on for a small dimension that the privacy checks flag:

```yaml
synthesis:
  per_table:
    DimProduct:
      marginals:
        segment_prior_rows: auto
```

and compare the quality report of the tables that read it with and without it. The AdventureWorks benchmark spec does this for `DimProduct`. Segments of thousands of rows hardly move: the posterior predictive changes by at most `a / (n + a)` in total variation (Props. 1721 and 1724). It applies to entity tables only. The estimates are listed per table under `segment_shrinkage` in the model summary.

**`marginals.segment_floor_rows`** (default 0, off) is an optional privacy control: a segment of `n` observations (non-null values the fit uses) gets the weight `max(dirichlet_prior, a, floor - n)`, so in the posterior predictive no source row of a segment carries more than `1 / floor` of the segment's own part of a covered column's law, plus at most `1 / N` (the table's or coarse group's `N` rows) through the parent law it is pooled with, and, with the prior held fixed (a fixed `segment_prior_rows`, and in `shape` mode the segment's median and spread unchanged), changing one row moves that law by at most `1 / floor` in total variation (Prop. 1726). It is a policy choice, like `k` in k-anonymity or the minimum cell frequency of a threshold rule in statistical disclosure control (Hundepool et al. 2012), and is never inferred from the data. Segments of at least `floor` rows are not affected. On AdventureWorks (seed 1) a floor of 20 raised the `DimProduct` distance-to-closest-record ratio from 0.62 to 0.71 for 7 more borderline quality checks; set it where the deploying organisation wants a per-row bound. It is not differential privacy: it bounds a predictive law, not the probability of an output, and the segments and the estimate depend on every row. DP mode remains the guarantee.

**`marginals.segment_prior_mode`** (default `shape`) says which columns are shrunk and toward what. With `shape`, only continuous columns (numbers and dates modelled as continuous) are shrunk, and the prior is the parent distribution (the table's, or a coarse group's when the segment has one) moved to the segment's median and scaled to its interquartile range, inside the parent's range: a segment whose median lies inside that range keeps it in the posterior mean, up to the interpolation between grid points (Prop. 1724), so what the fact tables read from it (which products sell, at what price) stays in place, and only the exact values of its few rows are smoothed. In this mode the `auto` estimate compares the segments' standardised shapes, since a segment's location is not evidence against pooling its shape. Categorical columns keep their own shares, and the floor does not cover them. With `table`, every column is shrunk toward the table's own distribution; this also moves each segment toward the table and weakens the joins (with 20 rows the fake-data science checks C09, C19 and C43 fail). `numeric` shrinks the same continuous columns toward the table without moving the prior.

On AdventureWorks (seed 1, the bench scorecard of 1,267 items) the `DimProduct` ratio is 0.62 with `auto` on that table, against 0.50-0.65 at 2.1 and a limit of 0.5, so the margin stays thin on this table. On Contoso with shrinkage off the product ratio is 1.79; `auto` raises it to 2.52 but costs the fact tables their price distributions (above). Where the distance margin of a small dimension matters more than fact-table fidelity, set a floor for that table under `per_table` and compare the fact tables' quality report with and without it. Shrinkage lowers how often a segment reproduces its own values; it does not rule out exact copies.

**`privacy.near_copy`** (default `off`): with `auto`, the engine redraws entity rows that are *near copies* of a real row. A near copy is closer to its nearest real row than that real row is to its own nearest distinct real neighbour, times `privacy.near_copy_ratio` (default 1). An exact copy of a real row that no other real row shares in the guard's encoding also counts (two real rows that differ only in rare levels share an encoding, so a copy of either is not flagged as exact). The guard runs on the tables the distance check covers, up to `privacy.near_copy_max_rows` rows (default 20,000; the search compares every synthetic row with every distinct real row, so its time grows with the square of the rows), and only when at least three of the distance columns are sampled by the table's model: a table with only two sampled distance columns and the rest computed (derived or aggregated columns) is not guarded. It uses the distance check's encoding (rank scores of numbers and one-hot codes of the 20 most frequent levels of each categorical, so two rows that differ only in rarer levels look the same to it), but fits the ranks and levels on the real rows only, while the scorecard fits them on real and synthetic rows together; the two distances, and so the guard's decisions and the scorecard's ratio, can differ. It redraws a near copy from its segment up to `privacy.near_copy_rounds` times. Rows that are redrawn later to satisfy an attribute rule or a unique key, and rows whose values change through them (a group effect), are checked again in the same rejection, for at most `privacy.near_copy_rounds` rounds and half of `rules.max_rejection_rounds`, so the remaining rounds enforce the rules alone. The sample log counts near copies, redraws and kept rows under `near_copies` (with `redrawn_by_rules`, `changed_by_rules` and `near_copy_rule_rounds` when rule redraws ran); `kept` counts the near copies among the rows emitted, recounted after the rule redraws and group effects of the last step. For an entity with a version history (SCD type 2), it is counted before the versions are added. A row redrawn only for being a near copy that ends the rule budget breaking a rule gets its earlier rule-valid row back, hidden draws included, and the log counts those rows (`restored_after_rules`).

The guard is a rule about distances. It is **not** a privacy guarantee. Whether a row is redrawn depends on the real rows near it. If the guard redraws until it succeeds, someone who knows the rule learns that no synthetic row sits inside a real record's ball, and Prop. 1723 shows that this rules out differential privacy for any ε, given a generator that can produce rows near the record. With a finite number of rounds some near copies are kept, and the sample log counts them. Prop. 1723 does not cover that case, and the guard gives no differential-privacy guarantee of its own. In DP mode (`synthesis.privacy.dp`) the engine is fitted on the DP seed database, so the guard measures distances to seed rows and is post-processing of the DP release: the DP guarantee stands, and the guard adds nothing to it. Ganev and De Cristofaro (2023) reconstruct records from exactly such holes. After the guard, the `dcr_ratio` of a guarded table no longer tests the generator on its own. The attacks above remain the privacy test, and DP mode remains the guarantee.

## Limits

- Results hold for the attacks run, not for every possible attack. Only differential privacy gives a guarantee against all attacks; this module measures, it does not protect.
- The release attacked is fitted on 40% of the people. It stands for a release of the same generator fitted on everyone, as in Anonymeter and the shadow-model literature.
- Small databases (tens of people) give wide intervals; the report says *review* rather than guess.

## Sources

- EDPB, Guidelines 02/2026 on anonymisation, version 1.0 for public consultation, adopted 7 July 2026.
- CJEU, C-413/23 P, EDPS v SRB, judgment of 4 September 2025.
- M. Giomi et al., A unified framework for quantifying privacy risk in synthetic data (Anonymeter), PoPETs 2023.
- T. Stadler, B. Oprisanu, C. Troncoso, Synthetic data: anonymisation groundhog day, USENIX Security 2022.
- F. Houssiau et al., TAPAS: a toolbox for adversarial privacy auditing of synthetic data, 2022.
- B. van Breugel et al., Membership inference attacks against synthetic data through overfitting detection (DOMIAS), AISTATS 2023.
- M. Meeus et al., Achilles' heels: vulnerable record identification in synthetic data publishing, ESORICS 2023.
- N. Carlini et al., Membership inference attacks from first principles (LiRA), IEEE S&P 2022.
- P. Kairouz, S. Oh, P. Viswanath, The composition theorem for differential privacy, ICML 2015.
- NIST SP 800-188, De-Identifying Government Datasets: Techniques and Governance, September 2023.
