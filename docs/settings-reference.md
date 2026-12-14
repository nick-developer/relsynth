# Settings reference

Generated from `relsynth.settings` (`python -m relsynth.settings > docs/settings-reference.md`); do not edit by hand. See [docs/settings.md](settings.md) for how settings are set.

| Key | Type | Default | Range / choices | Tunable | Meaning |
|---|---|---|---|---|---|
| `seed` | int | `7` | 0 … 9223372036854775807 |  | Same seed and spec give the same datasets. |
| `posterior.mode` | choice | `draw` | draw, mean |  | draw: one posterior draw of every parameter per dataset (posterior predictive synthesis); mean: posterior means (stable test data). |
| `posterior.datasets` | int | `1` | 1 … 10000 |  | Number of independent synthetic datasets (each its own posterior draw). |
| `posterior.sample_seed` | int | `None` | 0 … 9223372036854775807 |  | Seed of the parameter and data streams (default: seed). |
| `scale.default` | float | `1.0` | 0 … 1e+06 |  | Row multiplier for entities; facts follow their anchors. |
| `scale.tables` | map | `{}` |  |  | Per-table multipliers {table: factor}. An entity without its own factor takes the factor of the first parent it links to that has one (orders follow their customers); facts follow their anchors. |
| `scenario` | any | `None` |  |  | The scenario of `scenarios` applied to every dataset (null: the fitted model as it is). `relsynth run --scenario NAME` and `FittedModel.sample(scenario=...)` choose one per run. |
| `scenarios` | map | `{}` |  |  | What-if scenarios {name: {description, interventions: [...]}}: scale, shares, marginal, intensity and degree interventions applied while a dataset is sampled (docs/scenarios.md). |
| `segments.default_cap` | int | `8` | 1 … 512 | yes (log) | Upper bound on latent segments per table. |
| `segments.min_rows_per_segment` | int | `20` | 1 … 1e+07 | yes (log) | Rows per segment at least (also caps the segment count). |
| `segments.tables` | map | `{}` |  |  | Per-table segment caps {table: cap}. |
| `segments.stratify` | choice | `auto` | auto, none, map |  | auto \| none \| {table: [key, ...]}: segments nested in the rows of small copied parents. |
| `segments.stratify_max_levels` | int | `20` | 0 … 1e+06 |  | Largest code list used as strata without a Bayes-factor test. |
| `segments.stratify_max_cells` | float | `50000000.0` | 0 … 1e+12 |  | Budget of rows x segments per sweep for strata. |
| `segments.attribute_strata` | choice | `auto` | auto, none, map |  | auto \| none \| {table: column}: segments nested in an own column (only sales staff have quotas). |
| `segments.tie_headers` | bool | `True` |  |  | Order headers take the segment of their customer. |
| `segments.copied_budget_cells` | float | `20000000.0` | 0 … 1e+12 |  | Budget for one segment per row of copied tables. |
| `gibbs.iterations` | int | `120` | 1 … 1e+06 | yes (log) | Sweeps of the relational segment sampler. |
| `gibbs.final_iterations` | int | `30` | 0 … 1e+06 |  | Sweeps after merging segments. |
| `gibbs.max_final_iterations` | int | `120` | 0 … 1e+07 |  | Upper bound when extending the final sweeps until the split R-hat of their second half <= rhat_target. |
| `gibbs.rhat_target` | float | `1.1` | 1 … 10 |  | Convergence target of the final sweeps (split R-hat of the log-likelihood trace, second half; the first half is burn-in after the merge). |
| `gibbs.chains` | int | `1` | 1 … 1 |  | Reserved (one chain). |
| `gibbs.merge` | bool | `True` |  |  | Merge segments the data does not support. |
| `copula.mode` | choice | `rank` | rank, bayes, fast | yes | rank \| bayes \| fast: sampler of the correlation matrix. |
| `copula.sample_rows` | int | `1500` | 10 … 1e+08 | yes (log) | Rows used to fit a copula. |
| `copula.iterations` | int | `120` | 1 … 1e+07 |  | Sweeps of the copula sampler. |
| `copula.max_iterations` | int | `3000` | 0 … 1e+08 |  | Upper bound when extending the chain until it converges (every correlation: split R-hat <= rhat_target, or Monte Carlo standard error <= 0.01 on the Fisher-z scale). |
| `copula.rhat_target` | float | `1.1` | 1 … 10 |  | Convergence target (split R-hat); a correlation whose standard error is already below 0.01 on the Fisher-z scale passes too. |
| `copula.burn_in` | int | `60` | 0 … 1e+07 |  | Sweeps discarded. |
| `copula.lkj_eta` | float | `2.0` | 1e-06 … 1e+06 | yes (log) | LKJ prior concentration on the correlation. |
| `copula.grid` | int | `64` | 4 … 100000 | yes (log) | Grid of the rank likelihood. |
| `copula.min_rows` | int | `80` | 0 … 1e+09 | yes (log) | Fewer rows: independence copula. |
| `copula.pooled_cells` | float | `1000000.0` | 0 … 1e+12 | yes (log) | Budget of rows x columns^2 latent updates per sweep for the pooled copula (the one fact tables use); it is fitted on max(2 * sample_rows, pooled_cells / p^2) rows, because a dataset drawn from it shows the posterior spread, about 1/sqrt(rows fitted), in every correlation. |
| `copula.mh_steps` | int | `15` | 1 … 10000 |  | Metropolis steps per sweep of the correlation sampler (copula.mode bayes). |
| `copula.mcse_z` | float | `0.01` | 1e-06 … 1 |  | Fixed-width rule of the copula chain: a correlation whose Monte Carlo standard error on the Fisher-z scale is at most this passes the convergence test (Jones et al. 2006). |
| `marginals.bayesian_bootstrap` | bool | `True` |  |  | Draw continuous marginals by the Bayesian bootstrap. |
| `marginals.dirichlet_prior` | float | `0.25` | 0 … 1e+06 | yes (log) | Shrinkage of a segment's categorical law to the table's. |
| `marginals.max_levels` | int | `200` | 1 … 1e+07 | yes (log) | Levels kept per categorical (rarer ones pooled). |
| `marginals.tail_trim` | float | `0.0` | 0 … 0.5 | yes | Share trimmed from continuous tails. |
| `marginals.point_mass_knots` | bool | `False` |  | yes | Continuous columns with values holding at least 1/copula.grid of the rows (zero-inflated amounts, wages): give the rest of the column about copula.grid quantile knots. Off by default (each knot is a quantile of the data); turn it on in the spec, or per table, where such a column's tail matters. |
| `marginals.min_dependence_rows` | int | `5` | 0 … 1e+07 | yes | Rows away from the mode needed to model a column's dependence, in the whole table and in each segment's copula sample. |
| `marginals.fd_bf` | float | `100.0` | 1 … 1e+300 |  | Bayes factor to treat a categorical dependency as functional. |
| `marginals.joint_max_levels` | int | `64` | 1 … 1e+07 | yes (log) | Largest joint of dependent categoricals. |
| `marginals.joint_min_cramers_v` | float | `0.3` | 0 … 1 | yes | Association that joins two categoricals. |
| `marginals.same_value_pairs` | float | `0.0` | 0 … 1 |  | Two categoricals over the same codes that hold equal values in at least this share of the rows (and at least twice the chance share) are modelled as a pair: the later column is drawn as "equals the other" or as its own value, so the equal share and its dependence on the other columns are kept (first and last care unit, billing and shipping country). 0 (default) turns it off; set it in the spec or per table, for example 0.5. |
| `marginals.discrete_int_max` | int | `30` | 0 … 1e+07 |  | Integer columns with at most this many distinct values are modelled as discrete. |
| `marginals.max_obs` | int | `20000` | 10 … 1e+09 | yes (log) | Observations kept per continuous marginal (a seeded subsample above it). |
| `marginals.fd_sample_rows` | int | `50000` | 100 … 1e+10 |  | Rows of the seeded subsample on which functional dependencies are tested. |
| `marginals.segment_prior_rows` | float | `0.0` | 0 … 1e+06 or auto | yes | Prior weight, in rows, of an entity table's marginal in each segment's marginal (hierarchical shrinkage; a segment of n rows keeps n / (n + a) of its own distribution). auto: a is estimated per column and level of the hierarchy from how much the segments differ (empirical Bayes, a = (1 - rho) / rho with rho the intra-segment correlation; Prop. 1725), so segments that really differ keep their laws; a number fixes a for every column. 0 with segment_floor_rows 0 = off (2.1 output). |
| `marginals.segment_floor_rows` | float | `0.0` | 0 … 1e+06 | yes | Privacy floor: every segment marginal of an entity table that segment_prior_mode covers (continuous columns in shape and numeric mode, every column in table mode) holds at least this many rows of mass, so one source row carries at most 1 / this of the segment's own part, plus at most 1 / (rows of the table or coarse group) through the parent law it is pooled with (a segment of n observations gets a prior weight of at least this - n; Prop. 1726). A policy choice like k in k-anonymity, never read from the data; 0 = no floor. |
| `marginals.segment_prior_mode` | choice | `shape` | table, numeric, shape | yes | What the segment prior shrinks: table (every column toward the parent's marginal), numeric (continuous columns only: numbers and dates), shape (continuous columns only, the parent's shape moved to the segment's median and spread, so the segment keeps its location; with auto, a measures how far the segments' shapes differ). |
| `facts.min_group_rows` | int | `30` | 0 … 1e+09 | yes (log) | Rows below which a block borrows the coarser dimension's marginals. |
| `facts.frailty` | choice | `auto` | auto, on, off | yes | auto \| on \| off: heavy-tailed rows per parent (gamma frailty). |
| `facts.frailty_threshold` | float | `1.5` | 1 … 1e+06 | yes (log) | Dispersion index above which frailty is used. |
| `facts.pairs` | choice | `auto` | auto, poisson, occupancy |  | Default of fact.pairs. |
| `facts.multiplicity` | choice | `auto` | auto, none, partner, anchor, block |  | Default of fact.multiplicity. |
| `facts.count_model` | choice | `auto` | auto, poisson, dp | yes | Default of fact.count_model. |
| `facts.count_model_bf` | float | `100.0` | 1 … 1e+300 | yes (log) | Bayes factor for the Dirichlet-process count law. |
| `facts.group_fallback` | choice | `auto` | auto, anchor, partner |  | Default of fact.group_fallback. |
| `facts.link_degree` | choice | `auto` | auto, segment, dp | yes | Default of fact.link_degree. |
| `facts.orphans` | choice | `drop` | drop, keep |  | Default of fact.orphans (drop: rows with a key that names no parent row are left out). |
| `facts.orphans_min_rows` | int | `30` | 1 … 1e+09 |  | keep models a fact's orphan rows only when it has at least this many; fewer are dropped (a model of a handful of rows would reproduce them). |
| `facts.null_anchor` | choice | `drop` | drop, keep |  | Default of fact.null_anchor (drop: rows whose anchor key is null are left out). |
| `facts.link_degree_min_rows` | float | `50.0` | 0 … 1e+09 | yes (log) | auto gives a key a degree law only when each segment's links are spread over at least this many rows (Kish effective number, link-weighted); below it a few rows carry the links and attributes joined through the key would follow them. |
| `facts.frailty_min_rows` | int | `30` | 2 … 1e+09 |  | Rows of a segment needed to estimate its dispersion (frailty). |
| `facts.occupancy_z` | float | `-4.0` | -1000 … 0 |  | facts.pairs auto: a pair fact is an occupancy (each pair present or absent) when the z score of its pair repeats is below this ... |
| `facts.occupancy_min_expected` | float | `10.0` | 0 … 1e+09 |  | ... and at least this many repeats are expected under Poisson. |
| `facts.dp_count_sweeps` | int | `30` | 1 … 100000 |  | Gibbs sweeps of the Dirichlet-process count law's conditional draw. |
| `facts.segment_totals` | choice | `auto` | auto, off | yes | auto: the rows of a link with a count model are spread over the parent segments so that each segment's total follows the sum of its parents' counts (a Metropolis-Hastings kernel on the rows' parent segments, Prop. 1783), so small segments keep the source's count law; off: segments drawn from the link's segment weights alone (2.2 draws). |
| `facts.segment_total_sweeps` | int | `4` | 0 … 10000 |  | Sweeps (one proposal per row) of the facts.segment_totals kernel. |
| `facts.dp_count_start` | choice | `draw` | draw, balanced |  | Start of the DP count law's conditional draw: draw (i.i.d. counts brought to the total, so rare large counts are reachable; Prop. 1782) or balanced (every count near the mean, 2.2 draws, which can never reach a count above the largest pair sum). |
| `facts.null_partner` | choice | `auto` | auto, model, drop |  | auto \| model \| drop: rows whose partner key is NULL (an optional second link) are modelled as rows without a partner, a null level given the anchor segment (model), or left out of the model as in 2.2 (drop). auto is model, except in stage 2 of DP mode, where a NULL key is stage 1's noise and is left out. Not modelled (left out, as in drop): a fact whose partner is virtual, a fact that is the parent of a nested fact, and, with push-down, rows absent from the push-down sample. |
| `facts.joint_links` | choice | `auto` | auto, off | yes | Default of fact.joint_links. |
| `facts.joint_links_bf` | float | `100.0` | 1 … 1e+300 | yes (log) | Bayes factor the joint table of role-playing links must reach against independent links to be drawn jointly (fact.joint_links: auto). |
| `facts.joint_links_max_levels` | int | `4096` | 1 … 1e+07 |  | Most joint levels (product of the links' segment counts) a group of role-playing links is drawn over; larger groups stay independent. |
| `structure.structural_prior` | float | `0.9` | 0 … 0.999 | yes | Prior probability that an unseen combination is forbidden. |
| `structure.structural_pooling` | float | `3.0` | 0 … 1e+06 | yes | Prior concentration of the structural weights learned from a relation's group-columns (zero / one / free exchangeable across them, w ~ Dirichlet(kappa * (pi/2, pi/2, 1 - pi)) centred on structural_prior); blocks inside a free group-column keep the fixed weights. Learned weights keep fully complete relations complete. 0 keeps the fixed weights of structural_prior (v0.8). |
| `structure.beta_prior` | float | `0.5` | 1e-06 … 1e+06 | yes (log) | Beta prior of link and occupancy rates. |
| `structure.conditional_inclusion` | choice | `auto` | auto, none | yes | auto \| none: links never point at excluded parent levels. |
| `structure.inclusion_min_expected` | float | `10.0` | 0 … 1e+09 | yes (log) | Expected references needed to call a level excluded (Bayes factor e^n). |
| `structure.inclusion_fk_levels` | bool | `True` |  | yes | Also test the levels of the parent's own foreign keys with up to inclusion_max_levels values (a product subcategory never sold online), so links never reach a parent of a level the source never reaches through them, also one hop further (a product category through the subcategory key) (G4). |
| `structure.inclusion_max_levels` | int | `50` | 1 … 1e+06 | yes (log) | A candidate column with at most this many values is tested level by level (more: only null against set); performance and readability, not evidence. |
| `structure.inclusion_multiplicity` | choice | `bonferroni` | bonferroni, none | yes | bonferroni: each tested level needs inclusion_min_expected + log(levels tested for the link) expected references, so the chance of excluding any level by accident stays at exp(-inclusion_min_expected) however many levels are tested (Prop. 1786); none: inclusion_min_expected per level (2.2). |
| `structure.participation` | choice | `auto` | auto, none | yes | auto \| none: hurdle on the share of parents without children. |
| `structure.participation_unique` | bool | `True` |  | yes | Fill parents left without children also for a link inside a unique key (one disposition per account and type): a row moved to an empty parent cannot repeat such a key (Prop. 1914). false: such links are not repaired (2.3). |
| `structure.code_links` | choice | `segments` | attributes, segments | yes | attributes: a link of an entity to a small copied code list (a product's subcategory, a track's genre) is a categorical attribute of the row, drawn with its other attributes inside its segment, so the code keeps its dependence on them; segments: the link is chosen from the segment's share of each code row, independently of the row's attributes (1.0). |
| `structure.code_links_max_levels` | int | `64` | 3 … 1e+06 | yes (log) | Largest code list (copied parent rows) whose links structure.code_links attributes draws with the row's attributes. |
| `structure.link_affinity` | choice | `rows` | rows, share | yes | Default of link_affinity model (rows or share). |
| `uniqueness.mh_sweeps` | int | `20` | 0 … 1e+06 | yes (log) | Sweeps of the unique-key sampler. |
| `uniqueness.grain` | choice | `auto` | auto, none |  | auto \| none: unique keys of two foreign keys become grains. |
| `uniqueness.rake_rounds` | int | `3` | 0 … 10000 | yes | Rounds of raking for rule cells. |
| `uniqueness.free_parent_repair` | choice | `auto` | auto, off |  | auto \| off: rows the unique-key sampler cannot place get a parent drawn by the link model among the parents whose key is still free for the row (one owner per account); off: uniformly over all parents (2.x) (Prop. 1880). |
| `uniqueness.stratum_relabel` | choice | `on` | on, off |  | on \| off: rows the unique-key sampler cannot place because the key also holds the table's stratum column (one owner more than there are accounts) take another level of that column when every key and rule of the table then holds; off leaves them duplicated and reported (2.3) (Prop. 1918). |
| `trees.max_depth` | int | `auto` | 1 … 1e+06 or auto |  | auto \| int: deepest hierarchy level generated. |
| `trees.frailty` | choice | `auto` | auto, on, off | yes | auto \| on \| off: branching heterogeneity in trees. |
| `text.order` | int | `3` | 1 … 12 | yes | n-gram order of text columns. |
| `text.min_token_rows` | int | `3` | 1 … 1e+06 | yes | Rows a token must appear in. |
| `text.max_copy_ngram` | int | `8` | 1 … 1000 | yes | Longest rare source n-gram allowed in output. |
| `text.backoff_strength` | float | `2.0` | 0 … 1e+06 |  | Back-off weight of the n-gram model. |
| `text.max_retries` | int | `30` | 0 … 1e+06 |  | Retries before a text value is replaced. |
| `rules.max_rejection_rounds` | int | `25` | 0 … 1e+06 | yes (log) | Redraw rounds for rows that fail a check rule. |
| `rules.rake_max_levels` | int | `50` | 1 … 1e+07 |  | Rule cells: a column with more levels is not raked. |
| `rules.rake_max_cells` | int | `2000` | 1 … 1e+09 |  | Rule cells: largest joint table raked. |
| `rules.balance_floor` | choice | `auto` | auto, off |  | auto: a running balance (cumulative rule with an outflow column) that is negative on a share p of its source rows gets the floor 0 when the synthetic running sum would be negative on more than 2 p of rows, i.e. when the floor matches the source's share of negative rows better (Prop. 1787; never negative in the source: always a floor); off: only never-negative balances get the floor (2.2). |
| `rules.late` | choice | `enforce` | enforce, report |  | enforce \| report: check rules that read an aggregate column (directly or through a link) are enforced after the aggregates by redrawing the rows that break them; report: only counted (2.x) (Prop. 1881). |
| `rules.categorical_repair` | choice | `on` | on, off |  | on \| off: a row that still breaks a check rule after rules.max_rejection_rounds gets, for a categorical column the rule reads, a level that makes every attribute rule hold, drawn with its frequency among the valid rows of the row's segment; off: the row is kept and counted (Prop. 1890). |
| `rules.donor_fill` | choice | `off` | off, on |  | off \| on: a fact row that still breaks a check rule or unique key after rules.max_rejection_rounds takes the modelled attributes of a valid row of its latent segment that keep its rules and keys (its keys and links stay its own): 8 donors of its segment (any valid row when the segment has none), then 8 of all valid rows; a row no donor fits is removed or counted as before; off: the row is removed or counted as before (Prop. 1916). An entity row (an order header) that still breaks a check rule after the rejection rounds and the categorical repair takes, the same way, the modelled attributes of a valid row that keep its rules and the table's unique keys; its derived dates are recomputed from its own links; a row no random donor fits takes the first valid row, in random order (its segment's first), whose attributes keep its rules, when they read no group-level column (Prop. 1919). |
| `rules.derived_link_rules` | choice | `on` | on, off |  | on \| off: an entity's check rule that reads a link and a column derived from its modelled attributes (a date offset from another date) is enforced by redrawing the attributes, like a rule on the attributes themselves; tables without such a rule are drawn as before; off: 2.3 (link rules naming a modelled column are checked only when rows are redrawn for attribute rules or keys) (Prop. 1917). |
| `rules.scope_any_relabel` | choice | `on` | on, off |  | on \| off: a group that a scope: any rule over the table's stratum column finds without a satisfying row gets one of its free rows relabelled with a satisfying level (Prop. 1915); off: the group is left and reported. |
| `repair.pair_tries` | int | `200` | 0 … 1e+07 | yes (log) | Degree-preserving swaps tried per repeated pair or self-link before the pair is dropped. |
| `repair.constraint_rounds` | int | `200` | 0 … 1e+07 | yes (log) | Redraw rounds of entity rows that break a check rule or a unique key. |
| `repair.thin_rounds` | int | `200` | 0 … 1e+07 |  | Rounds of anchor thinning (participation of facts). |
| `repair.tree_redraws` | int | `40` | 0 … 1e+06 |  | Redraws of a hierarchy that breaks a depth or cycle rule. |
| `repair.unique_code_rounds` | int | `50` | 1 … 1e+06 |  | Redraw rounds of identifier codes until they are distinct. |
| `repair.participation_rounds` | int | `4` | 0 … 10000 |  | Rounds that move rows away from parents the participation hurdle leaves empty. |
| `repair.occupancy_rounds` | int | `20` | 0 … 10000 |  | Redraws that give every parent its mandatory first row in occupancy facts. |
| `detection.group_effect_share` | float | `0.95` | 0 … 1 |  | A group effect holding on fewer source groups than this share is reported. |
| `detection.scd_stable_share` | float | `0.99` | 0 … 1 |  | SCD2 stable auto: columns equal across versions on at least this share of keys. |
| `detection.scd_wellformed_share` | float | `0.99` | 0 … 1 |  | SCD2: below this share of source closed latest versions ending after their start, the source's own version lengths (signs included) are kept. |
| `detection.scd_max_versions` | int | `50` | 1 … 1e+06 |  | Largest number of versions per key modelled exactly (more are pooled). |
| `evaluation.thresholds` | map | `{}` |  |  | Fixed tolerances of the scorecard by name (ks, tvd, auc, ...; see the table below). Each limit is the larger of its tolerance and its sampling limit. |
| `evaluation.assoc_max_rows` | int | `20000` | 100 … 1e+09 |  | Rows sampled for the association metrics. |
| `evaluation.discriminator_rows` | int | `5000` | 100 … 1e+09 |  | Rows sampled per side for the discriminator AUC. |
| `evaluation.privacy_check` | bool | `True` |  |  | Run the quick membership privacy check after `relsynth run` / `relsynth.run` (a proxy release fitted on a third of a sample of people; docs/privacy.md). Never changes the synthetic data. |
| `evaluation.privacy_check_people` | int | `3000` | 50 … 1e+07 |  | People sampled for the quick privacy check (a third fit the proxy, a third are unseen, a third are the attacker's reference). |
| `evaluation.score.weights` | map | `None` |  |  | Weights of the overall score {fidelity, utility, privacy, integrity}: non-negative, summing to 1 (null: 0.25 each). The overall score is their weighted geometric mean (docs/metrics.md, Score and grade). |
| `evaluation.score.bands` | map | `None` |  |  | Lowest overall score of each grade {A, B, C, D, E}, falling strictly (null: 90, 80, 70, 60, 50; below E is F). |
| `evaluation.score.gates` | map | `None` |  |  | Highest grade when a gate is hit {privacy_fail, integrity_fail, privacy_missing}; a grade A-F or null to turn the gate off (null: D, C, C). |
| `evaluation.score.privacy_context` | str | `internal` |  |  | Release context of the privacy report the score judges (internal, partner, public or one the privacy config defines). |
| `per_table` | map | `{}` |  |  | Per-table settings {table: {copula: {...}, marginals: {...}, text: {...}}}. |
| `settings_file` | str | `None` |  |  | A settings file merged under this block (a path relative to the spec, or preset:fast / preset:thorough). The spec's own keys win. See docs/settings.md. |
| `binary.generator` | choice | `placeholder` | none, placeholder, random |  | Content of binary columns (images, files), default placeholder: none keeps NULL (2.1); placeholder writes a valid tiny file of the value's MIME type padded with zero bytes to a length drawn from the source's length law (never longer than the suppress_small_counts-th longest source value), and random bytes for a type without a placeholder (PNG, GIF, JPEG and PDF have one); random writes random bytes of such a length. Never copies source bytes; changes only the binary columns (docs/binary.md). |
| `privacy.suppress_small_counts` | int | `5` | 0 … 1e+06 |  | Counts below this are suppressed in the diagnostics bundle; a binary column's length shared by fewer values is only released as its power-of-two bin. |
| `privacy.dp` | map | `None` |  |  | Differential privacy mode: unit, epsilon or rho, delta, public_tables, public, max_degree, spec_is_public and expert keys; validated by relsynth.dp (docs/dp.md). Off when absent. |
| `privacy.near_copy` | choice | `off` | auto, off |  | auto: redraw entity rows that sit closer to a real row than that row's nearest distinct real neighbour (tables the distance check covers, up to near_copy_max_rows rows); off. A distance rule, not a privacy guarantee (docs/privacy.md). |
| `privacy.near_copy_ratio` | float | `1.0` | 0 … 100 |  | A synthetic row is a near copy when its distance to its nearest real row is below this times that row's nearest-distinct-neighbour distance. |
| `privacy.near_copy_rounds` | int | `20` | 0 … 1e+06 |  | Redraws of a near copy before it is kept and counted in the sample log. |
| `privacy.near_copy_max_rows` | int | `20000` | 0 … 1e+12 |  | Largest entity table the near-copy guard runs on (it compares every synthetic row with every distinct real row, in memory-bounded blocks; time grows with the square of the rows). |
| `pushdown.mode` | choice | `auto` | auto, on, off |  | auto \| on \| off: fit eligible fact tables from exact statistics computed where the data lives (row counts, rows per key and key pair, distinct keys, rank-score sums) and a uniform sample for their attribute models, instead of loading them. auto: facts with at least min_rows rows; on: every eligible fact; off: load every table. |
| `pushdown.min_rows` | int | `1000000` | 0 … 1e+15 |  | Rows from which auto mode pushes a fact table down. |
| `pushdown.sample_rows` | int | `500000` | 1 … 1e+12 | yes (log) | Rows of a pushed-down fact sampled (seeded, uniform) for its attribute models; the relational model always uses every row through the statistics. |
| `generator` | str | `copula` |  |  | Default generator plug-in of every table's attribute columns (a table's own `generator` wins): copula (Bayesian Gaussian copula, relsynth 1.0), independent, cart, or an installed plug-in. |
| `generator_selection.mode` | choice | `off` | off, auto, trial |  | off \| auto \| trial: how each table's generator is chosen when the table names none. off: synthesis.generator. auto: rules on the table's rows, column kinds and compute, from published comparisons. trial: fit, sample and score every candidate on the real data and keep the best (fewest failed privacy items, then the highest scorecard share). Not allowed in differential privacy mode. See docs/generators.md. |
| `generator_selection.seeds` | int | `1` | 1 … 10 |  | Seeds per candidate in trial mode (1 to 10): synthesis.seed, then the next ones. |
| `generator_selection.candidates` | any | `None` |  |  | Generators trial and auto may choose from (default: every installed one). |
| `compute.preset` | str | `cpu` |  |  | cpu \| gpu-auto \| gpu-single \| gpu-multi, or a preset of compute.file: the devices generator plug-ins may use. The default engine is CPU-only; see docs/compute.md. |
| `compute.file` | str | `None` |  |  | A compute.yaml with more presets (relative to the spec). |
| `compute.overrides` | map | `{}` |  |  | Expert settings that replace the preset's fields: device, gpus, devices, backend, precision, batch_size, memory_limit, threads, fallback. |
| `workers` | int | `auto` | 1 … 4096 or auto |  | auto \| an integer >= 1: processes the fit, the sample and the assessment may use (docs/runtime.md). auto (default) is the CPUs this process may run on (its CPU affinity and a container's CPU limit). The same seed gives the same data with any number. |
| `streams` | choice | `keyed` | keyed, sequential |  | keyed \| sequential: keyed (default) gives every independent job (a table's attribute fit, a segment's copula, a partition of a fact) its own random stream keyed by labels that name it, so jobs run in parallel with the same output for any number of workers; sequential is the single fitting stream of 2.3 and earlier (with runtime.executor none it reproduces the 2.3 draws). |
| `runtime.executor` | choice | `auto` | auto, none, local, process, spark |  | auto \| none \| local \| process \| spark: auto (default) generates the facts in partitions (docs/runtime.md), in this process with one worker or without fork (Windows, macOS) and in a pool of forked worker processes with more; none samples in one process as relsynth 1.0 to 2.3; local runs the partitions in this process, process in a pool of worker processes, spark as the tasks of a Spark job. The same seed gives the same data with auto, local, process or spark and any number of workers (none draws as 2.3 did, so its data differ). |
| `runtime.workers` | any | `None` |  |  | Worker processes (process) or tasks at once (spark); default: synthesis.workers (process) or the Spark context's default parallelism. |
| `runtime.partition_rows` | int | `1000000` |  |  | Fact rows per partition (about); part of the output's identity: change it and the draws change. |
| `runtime.start` | any | `None` |  |  | process executor: fork (default on Linux), spawn or forkserver. |
| `runtime.master` | any | `None` |  |  | spark executor: the master URL when no Spark session is active (default local[workers]). |

## `evaluation.thresholds`

Fixed tolerances of the scorecard. Each item's limit is the larger of its tolerance and its sampling limit, so lowering a tolerance never makes a check stricter than its noise allows.

| Key | Default |
|---|---|
| `ks` | `0.08` |
| `tvd` | `0.08` |
| `null_diff` | `0.03` |
| `assoc_max` | `0.15` |
| `auc` | `0.65` |
| `card_ks` | `0.12` |
| `card_mean_rel` | `0.1` |
| `join_tvd` | `0.1` |
| `fk_integrity` | `1.0` |
| `tree_depth_tvd` | `0.12` |
| `fanout_ks` | `0.12` |
| `time_tvd` | `0.1` |
| `tstr_ratio` | `0.85` |
| `text_rare_leaks` | `0` |
| `dcr_ratio` | `0.5` |
| `exact_match` | `0.01` |
| `rule_violation` | `0.0` |
| `pair_repeat` | `0.01` |
| `novel_combination` | `0.005` |
| `rows_removed` | `0.01` |
