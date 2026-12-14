# SPDX-License-Identifier: Apache-2.0
"""The specification schema: every key the YAML file accepts, with its type,
default and meaning, in one table.

`check_keys(raw)` reports keys that are not in the schema (a typo is an error,
with the closest valid key as a hint), so a misspelt option is never ignored in
silence.  `docs/spec-reference.md` is generated from this table
(`python -m relsynth.schema > docs/spec-keys.md`), so the reference cannot drift
from what the code reads.
"""
from __future__ import annotations

import difflib

# (type, default, meaning); "map" = free keys (table or column names)
S = {
    "spec": {
        "version": ("int", 1, "Format version of the file."),
        "name": ("str", "draft", "Label used in reports and file names."),
        "description": ("str", None, "Free text about the model (kept, not read)."),
        "source": ("source", None, "Where the real data is read from (required for `run`)."),
        "target": ("target", "csv into ./synthetic", "Where the synthetic data is written."),
        "tables": ("map of table", None, "Every table: role, columns, keys and modelling options."),
        "relationships": ("list of relationship", [], "Foreign keys (declared or inferred)."),
        "rules": ("list of rule", [], "Business rules: checks, derived columns, aggregates, running balances."),
        "synthesis": ("synthesis", "defaults", "Method and statistical parameters (all optional)."),
        "review": ("list of str", [], "What introspect inferred, and its questions (lines starting ASK)."),
    },
    "source": {
        "kind": ("csv | parquet | files | iceberg | delta | sqlite | postgresql | mssql | oracle | mysql | mariadb | databricks | fabric | snowflake | bigquery | sqlalchemy", "csv",
                 "csv / parquet / files: one <table>.csv, .csv.gz or .parquet file per table in `path`; sqlite: "
                 "`path` to a file; iceberg: `catalog` (PyIceberg catalog properties) or a local `path` (a SQL "
                 "catalog in <path>/catalog.db), tables in namespace `schema`; delta: `path`, a folder or object-store "
                 "URI (s3://, abfss://) with one folder per table; postgresql, mssql, oracle, mysql, mariadb, databricks, fabric, snowflake, bigquery (or sqlalchemy for any other "
                 "engine): `url`."),
        "path": ("str", None, "Folder (files) or file (sqlite); relative to the spec's folder."),
        "url": ("str", None, "Database URL, e.g. postgresql://user@host/db, mssql+pyodbc://user@host/db?driver=ODBC"
                "+Driver+18+for+SQL+Server, oracle://user@host:1521/?service_name=ORCLPDB1 (driver chosen "
                "when omitted)."),
        "url_env": ("str", None, "Environment variable that holds the URL (with its password), used instead of "
                    "`url`: keeps the password out of the file. Specs written for sharing (introspect drafts, "
                    "exported spec.yaml, bundles) show the URL with *** for the password and set url_env "
                    "(RELSYNTH_SOURCE_URL)."),
        "password_env": ("str", None, "Environment variable that holds only the password; the URL then carries "
                         "user, host and database."),
        "schema": ("str", None, "Database schema to read or write (Oracle: the owning user)."),
        "include": ("list of str", None, "Table-name patterns (regular expressions) to read."),
        "exclude": ("list of str", None, "Table-name patterns to leave out."),
        "null_values": ("list of str", [""], "CSV fields read as null. Only an empty field by default, so 'NA' "
                        "(Namibia), 'None' and 'null' stay values; e.g. ['', 'NULL', 'n/a']."),
        "connect_args": ("map", None, "Driver connection arguments (TLS settings, timeouts), passed to the driver "
                         "as they are."),
        "engine_options": ("map", None, "SQLAlchemy engine options (pool_size, pool_recycle, ...)."),
        "auth": ("map", None, "Cloud warehouses: how to sign in, without secrets in the file. `method` (databricks: "
                 "token, oauth-m2m, azure-sp, oauth-u2m, azure-u2m, default; fabric: default, azure-sp, azure-cli, managed-identity, interactive, sql-login; snowflake: key-pair, pat, oauth, password, sso, workload-identity, default; bigquery: default, service-account, external-account, impersonate) and the environment variables that hold "
                 "the secrets as <name>_env (token_env, client_id_env, client_secret_env, tenant_id_env, password_env, private_key_passphrase_env) or key "
                 "files as <name>_file. Without it: databricks uses DATABRICKS_TOKEN when set, else the platform's credential chain; fabric uses the Azure credential chain; snowflake uses the URL's password; bigquery uses Application Default Credentials."),
        "guards": ("map", None, "Cloud warehouses: cost guards. query_tag (default relsynth: marks every query in "
                   "the warehouse's history), max_rows (largest table read into memory), max_bytes (largest "
                   "estimated scan of one statement, e.g. 100GB). `relsynth plan` reports the bytes each table costs."),
        "bulk": ("map", None, "Cloud warehouse targets: the load path. databricks: {method: insert} (multi-row "
                 "INSERT, the default), {method: volume, volume: /Volumes/cat/schema/vol} (Parquet staged in a "
                 "Unity Catalog volume, then COPY INTO) or {method: path, path: <location the warehouse reads>}. fabric: {method: insert} (ODBC parameter arrays, the default) or {method: copy, stage: https://<account>.dfs.core.windows.net/<container>/<dir>} (Parquet staged in ADLS Gen2 or OneLake, then COPY INTO). snowflake: {method: insert} (multi-row INSERT, the default) or {method: stage} (Parquet PUT in a temporary stage, then COPY INTO). bigquery: {method: load} (load jobs from Parquet, the default) or {method: insert} (DML INSERT)."),
        "catalog": ("map", None, "Iceberg: the properties of a PyIceberg catalog (type: rest | glue | hive | sql | "
                    "..., uri, warehouse, name). Secrets come from the environment (storage_env, or the platform's "
                    "credential chain)."),
        "storage": ("map", None, "Iceberg and Delta on object storage: storage options without secrets, e.g. "
                    "{s3.endpoint: ..., s3.region: ...} (Iceberg) or {AWS_REGION: ..., AZURE_STORAGE_ACCOUNT_NAME: ...} "
                    "(Delta)."),
        "storage_env": ("map", None, "Iceberg and Delta: storage option -> environment variable holding its value "
                        "(keys and tokens stay out of the file)."),
        "snapshot": ("int or map", None, "Iceberg and Delta sources: the version to read (Iceberg snapshot id, Delta "
                     "version), one value or table -> value. Default: the current version; the bundle records "
                     "what was read."),
        "as_of": ("str", None, "Iceberg and Delta sources: read every table as it was at this ISO time (one "
                  "consistent instant for all tables)."),
        "format": ("csv | parquet", "csv", "File format written (target of kind files)."),
        "engine": ("auto | duckdb | pandas", "auto", "Folders and lakehouse tables: what computes the statistics and samples of "
                   "pushed-down facts. duckdb runs SQL over the files without loading them; pandas reads the "
                   "needed columns into memory (the 1.0 path); auto is duckdb when it is installed."),
        "duckdb": ("map", None, "Folders, engine duckdb: memory_limit (e.g. '4GB'), threads, temp_directory "
                   "(where larger-than-memory sorts and groupings spill)."),
    },
    "target": {
        "kind": ("csv | parquet | files | iceberg | delta | sqlite | postgresql | mssql | oracle | mysql | mariadb | databricks | fabric | snowflake | bigquery | sqlalchemy", "csv",
                 "As for source; csv and parquet write one file per table."),
        "path": ("str", "synthetic", "Output folder or SQLite file; dataset i > 1 goes to <path>_i."),
        "url": ("str", None, "URL of the target database."),
        "url_env": ("str", None, "As for source (RELSYNTH_TARGET_URL in shared specs)."),
        "password_env": ("str", None, "As for source."),
        "schema": ("str", None, "Target schema (created when missing on PostgreSQL and SQL Server); dataset i > 1 "
                   "goes to <schema>_i."),
        "if_exists": ("replace | append | truncate | fail", "replace", "replace: drop and create the tables; "
                      "append: insert into existing tables; truncate: delete the rows of the existing tables "
                      "(children first) and insert, keeping the target's DDL and constraints; fail: stop when a "
                      "table exists."),
        "structure": ("auto | clone | infer | existing", "auto", "How target tables are created. clone: the "
                      "source's DDL (column types, nullability, primary, unique and foreign keys, indexes, identity "
                      "columns) when source and target are databases; infer: from the specification (keys and "
                      "links as constraints) and the data's types; existing: tables created beforehand. auto: clone "
                      "when possible, else infer."),
        "connect_args": ("map", None, "As for source."),
        "engine_options": ("map", None, "As for source."),
        "auth": ("map", None, "As for source."),
        "guards": ("map", None, "As for source."),
        "bulk": ("map", None, "As for source."),
        "catalog": ("map", None, "As for source."),
        "storage": ("map", None, "As for source."),
        "storage_env": ("map", None, "As for source."),
        "partition_by": ("map", None, "Iceberg and Delta targets: table -> list of partition expressions. Iceberg: "
                         "column, year(c), month(c), day(c), hour(c), bucket(n, c), truncate(n, c); Delta: columns."),
        "format": ("csv | parquet", "csv", "File format of a files target."),
        "timescale": ("map", None, "PostgreSQL targets with TimescaleDB: hypertables (auto: the source's "
                      "hypertables and tables whose series, sequence or fact time column is a date or datetime; "
                      "none; or {table: time column}) and chunk_interval (e.g. '7 days')."),
    },
    "table": {
        "role": ("entity | fact | view", "entity", "entity: a thing (customer, product, order header); fact: an event "
                 "or link whose rows exist because of its parents (sales lines, visits); view: a table that is the "
                 "join of others (rebuilt, never modelled)."),
        "mode": ("synthesize | copy", "synthesize", "copy keeps the table exactly (reference data, calendars, code "
                 "lists, or any dimension you want to keep: see the recipe 'copy dimensions, synthesise facts')."),
        "primary_key": ("column", None, "Key column; synthetic keys are new values (1..n for integers)."),
        "columns": ("map of column", None, "Column name -> type, or -> {type, options}."),
        "unique": ("list of keys", [], "Keys no two rows share: [a, b], or on facts {columns, where} (a filtered "
                   "unique index). A key of two foreign keys makes the table a grain (occupancy of pairs)."),
        "partial_unique": ("list of {columns, where}", [], "Same as a filtered `unique` entry."),
        "fact": ("fact", {}, "How fact rows are generated (anchor, partner, header, time)."),
        "dimensions": ("list of dimension", [], "Levels implied inside an entity: a code column that determines "
                       "others (GeoAreaKey -> State, Country, Continent), generated through a copied level table."),
        "key_order": ("column", None, "Keys numbered in the order of this column (order numbers follow order dates)."),
        "view_of": ("table", None, "For role view: the base table the view is rebuilt from."),
        "group_effects": ("list of group_effect", [], "Columns shared by all rows of a group (one price factor per "
                          "category and day): one value drawn per group."),
        "link_affinity": ("list of link_affinity", [], "Two links that point at matching parents more often than "
                          "chance (customer and store in one area)."),
        "scd": ("scd", None, "Slowly changing dimension type 2: rows are versions of a natural key."),
        "unknown_members": ("list of key values", None, "Rows that stand for 'no member' (key -1 'Unknown'): copied, "
                            "kept out of the model, referenced with the source's share."),
        "bridge": ("bridge", None, "Weights that sum to 1 (or `total`) over the rows of a group (multivalued "
                   "dimension / allocation)."),
        "generator": ("name | generator", "synthesis.generator", "Generator plug-in of the table's attribute "
                      "columns: a name (copula, independent, cart, or an installed plug-in) or {name, version, "
                      "options}. See docs/generators.md."),
        "sequence": ("sequence", None, "The rows are events in the history of a parent entity (a customer's "
                     "orders): their times are drawn jointly per entity (inter-arrival, burstiness, life span, "
                     "seasonality, trend). See docs/timeseries.md."),
        "series": ("series", None, "The rows are regular series, one per parent entity (a meter's hourly load): "
                   "generated by the series model for each synthetic parent. See docs/timeseries.md."),
        "description": ("str", None, "Free text (kept, not read)."),
    },
    "series": {
        "entity": ("column", None, "Foreign key to the entity that owns each series (MeterKey)."),
        "time": ("column", None, "Datetime column on a regular grid."),
        "values": ("list of column", "number columns", "Value columns."),
        "ar": ("int", 2, "Order of each series' autoregressive residual."),
        "factor_ar": ("int", 2, "Order of the common factor's autoregression."),
        "day": ("bool", True, "Daily profile (sub-daily steps)."),
        "week": ("bool", True, "Day-of-week profile."),
        "year": ("auto | bool", "auto", "Month-of-year profile (auto: series longer than 300 days)."),
    },
    "sequence": {
        "entity": ("column", None, "Foreign key to the entity whose history the rows are (CustomerKey)."),
        "time": ("column", None, "When the event happened: a date or datetime column, or a lookup fk.col into "
                 "a calendar table (OrderDate = OrderDateKey.FullDateAlternateKey)."),
        "window": ("auto | none | {start, end}", "auto", "When each entity can have events. auto: from the check "
                   "rules that compare the time with a column of the entity (days(OrderDate) < "
                   "days(CustomerKey.EndDT)); {start, end}: columns of the entity (inclusive); none: the source's "
                   "time range."),
        "bucket": ("day | week | month | quarter | year", "month", "Calendar bucket of the trend and season profile "
                   "per segment."),
        "weekly": ("bool", True, "Day-of-week rates."),
        "hourly": ("auto | bool", "auto", "Hour-of-day profile (auto: for datetime columns)."),
        "shrinkage": ("number", 1.0, "Prior standard deviation of a segment's parameters around the pooled fit."),
        "min_entities": ("int", 30, "Segments with fewer entities use the pooled parameters."),
        "redraws": ("int", 10, "Redraws of an entity whose new times break a check rule; then the engine's times "
                    "are kept."),
        "calendar": ("auto | pooled | segment", "auto", "One trend and season profile per segment, or one shared "
                     "by all. auto: per segment only when a Bayes factor over the bucket counts decisively prefers "
                     "it (Prop. 1784); small segments share one."),
        "calendar_bf": ("number", 100.0, "Bayes factor for one calendar per segment over a shared one that "
                        "calendar auto requires (100: decisive on Jeffreys' scale, as facts.count_model_bf)."),
        "calendar_draw": ("bool", False, "Draw the calendar from its posterior for each dataset. Off: the calendar "
                          "stays at its posterior mean and the life times carry the uncertainty (Prop. 1784)."),
        "process": ("renewal | hawkes", "renewal", "How the events between an entity's first and last event "
                    "arrive: renewal (gamma gaps, bursty to regular) or hawkes (self-exciting clusters: an event "
                    "triggers more events; Bayesian Hawkes process with an exponential kernel)."),
        "states": ("column | {column, prior}", None, "A status column of the events whose sequence along each "
                   "entity's history follows a Markov chain per segment, with status-dependent gaps (semi-Markov). "
                   "prior: strength of the pooled chain in each segment's transition posterior (1.0)."),
    },
    "sequence_states": {
        "column": ("column", None, "The status column (categorical, boolean or integer)."),
        "prior": ("number", 1.0, "Dirichlet prior strength per status level, centred on the pooled chain."),
    },
    "sequence_window": {
        "start": ("column", None, "Column of the entity: first possible event time."),
        "end": ("column", None, "Column of the entity: last possible event time."),
    },
    "generator": {
        "name": ("str", "copula", "Registered generator name (`relsynth generators list`)."),
        "version": ("version specifier", None, "Pin of the generator's model version, e.g. '>=1.0,<2' or '==1.0'."),
        "options": ("map", {}, "Options passed to the generator (its own documentation lists them)."),
    },
    "fact": {
        "anchor": ("table | relationship name | key column", "first parent", "Parent whose rows generate the fact "
                   "rows (rows per customer); scaling it scales the fact. A key column (OrderDateKey) or a "
                   "relationship name picks one role of a role-playing dimension."),
        "partner": ("table | relationship name | key column", "next parent", "Second dimension of the block model "
                    "(customer segment x product segment rates)."),
        "pairs": ("auto | poisson | occupancy", "auto", "Rows per (anchor, partner) pair as counts, or each pair "
                  "present or absent."),
        "multiplicity": ("auto | none | partner | anchor | block", "auto", "For occupancy facts: rows per present "
                         "pair beyond the first, grouped by."),
        "count_model": ("auto | poisson | dp", "auto", "Rows per anchor: Poisson/negative binomial or a "
                        "Dirichlet-process count law."),
        "group_fallback": ("auto | anchor | partner", "auto", "Which dimension's marginals a sparse block borrows."),
        "link_degree": ("auto | segment | dp", "auto", "Degree law of the two keys of a link table (bonds per "
                        "atom as the second atom, actors per movie). auto: a key whose degrees prefer a "
                        "Dirichlet-process or negative-binomial law by the count-model Bayes factor gets it, with "
                        "the block totals kept (unless its links sit on fewer than facts.link_degree_min_rows "
                        "effective rows). segment: rows spread within segments as in 1.0. dp: the DP law on "
                        "every modelled key."),
        "orphans": ("drop | keep", "drop", "Rows whose foreign key names a row missing from its parent "
                    "table (votes on deleted posts). drop: left out of the model and the output. keep: their "
                    "attributes, and which of their keys are set, missing or null, are modelled as a table of "
                    "their own, and the output has that share of rows with new keys that name no parent row "
                    "(the source's dangling keys, with its rows per missing key). Not applied to facts with an "
                    "order header, composite links or offset keys, read through statistics, or with fewer "
                    "orphan rows than facts.orphans_min_rows."),
        "null_anchor": ("drop | keep", "drop", "Rows whose anchor key is null (an emergency-department visit "
                        "that led to no admission, a payment with no invoice). drop: left out of the model and the "
                        "output. keep: modelled with the orphan rows as a table of their own (their attributes and "
                        "which of their other keys are set or null), and the output has that share of rows with a "
                        "null anchor; their other set keys are taken from synthetic fact rows, a key read through "
                        "the anchor keeps its modelled state (set or null, as in the source rows), and other lookups "
                        "through the anchor are null there. Not applied where `orphans` keep is not (order header, "
                        "composite links, offset keys, statistics, fewer rows than facts.orphans_min_rows). "
                        "Prop. 1902."),
        "joint_links": ("auto | off", "auto", "Extra links of the fact to the same parent table (a role-playing "
                        "dimension: payment and receiving currency, origin and destination) drawn jointly over "
                        "their observed combinations; combinations held by fewer than "
                        "privacy.suppress_small_counts rows are drawn as independent links. auto: when the joint table beats "
                        "independence by facts.joint_links_bf. off: each link drawn on its own."),
        "time_column": ("column", None, "Date column with a seasonal profile per segment."),
        "time_bucket": ("day | week | month | quarter | year", "month", "Bucket of the seasonal profile."),
        "condition_on_parents": ("bool | list of fk.col", True, "Condition measures on parents' continuous "
                                 "attributes (unit price follows list price)."),
        "header": ("header", None, "Order header carried on the lines: {key, columns, line_number}."),
    },
    "header": {
        "key": ("column", None, "Document number (SalesOrderNumber)."),
        "columns": ("list of column", None, "Columns the document number determines (customer, dates, currency)."),
        "line_number": ("column", None, "Line number column, generated 1..n per document."),
    },
    "dimension": {
        "key": ("column", None, "The code (GeoAreaKey)."),
        "columns": ("list of column", None, "Columns it determines (State, Country, Continent)."),
        "anchor": ("column", None, "A coarse determined column kept as a modelled attribute (Country)."),
    },
    "column": {
        "type": ("id | integer | float | categorical | boolean | date | datetime | text | pii | lookup | sequence | "
                 "constant | binary", None, "What the column holds (see the column types table)."),
        "nullable": ("bool", True, "Informational; null shares are always learned from the data."),
        "min": ("number", None, "Hard lower bound of a number column."),
        "max": ("number", None, "Hard upper bound."),
        "decimals": ("int", "from the source", "Stored precision of a number column."),
        "lookup": ("fk.col path | keyed lookup", None, "For type lookup: the value of a parent's column, or "
                   "{table, match, value} into a reference table."),
        "on_null_path": ("null | link", "null", "For a lookup key `fk.col` that is also a link: what rows whose "
                         "`fk` is null get. `null` (default) leaves the key null. `link` draws the key as an ordinary "
                         "link to its parent on those rows, so a medication given outside any admission still "
                         "belongs to a patient; rows with an `fk` keep the value read through it."),
        "map": ("map", None, "Lookup values mapped through a fixed table (country -> currency)."),
        "default": ("any", None, "Value for codes outside `map`."),
        "offset_from": ("column", None, "This date/number = that column + a modelled gap (delivery = order + 0..7 "
                        "days; an answer's last activity = its creation + a gap that is often 0). The column may be in a "
                        "parent table, as a path through foreign keys (`fk.column`), and may itself be an offset; a cycle "
                        "is refused. A date offset from a number column reads it as a year (1 January of that year) "
                        "when its values are whole numbers 1000-3000 (`offset_base: auto`, the default); "
                        "`offset_base` sets the unit explicitly. A date offset from a datetime base counts whole days "
                        "from the base's calendar day, so a date on the day of an 18:00 event stays on that day "
                        "(Prop. 2000)."),
        "offset_base": ("auto | year | days", "auto", "Unit of a number `offset_from` base for a date: `year` "
                        "(1 January of that year), `days` (a day number), or `auto` (years when every value is a "
                        "whole number 1000-3000)."),
        "offset_fallback": ("column | fk.col", None, "For a date with `offset_from`: the base of rows whose "
                            "`offset_from` base is null (an event with no admission starts from the patient's anchor "
                            "year); a number column is read as a year as for `offset_from`."),
        "ratio_of": ("column | fk.col", None, "This number = that number x a modelled factor (unit price = list "
                     "price x one of 16 factors)."),
        "ratio_same_as": ("column", None, "Use the factor of another ratio column (unit cost moves with unit "
                          "price)."),
        "text": ("text", None, "Options of a text column."),
        "pii": ("pii", None, "Options of a pii column."),
        "binary": ("binary", None, "Options of a binary column (content generator, MIME type)."),
        "within": ("column", None, "For type sequence: numbered 1..n within each value of this column."),
        "start": ("int", 1, "For type sequence: first number."),
        "base_column": ("column", None, "For views: the base-table column this view column copies."),
        "distribution": ("distribution", None, "Draw the column from a stated law instead of the learned one."),
        "description": ("str", None, "Free text (kept, not read)."),
    },
    "text": {
        "condition_on": ("column | list of columns", None, "Column(s) the text depends on (category of a product "
                         "title; category and priority of a ticket)."),
        "method": ("ngram | lm | pe", "ngram", "Text method: the n-gram model (1.0; DP n-gram release with dp), a "
                   "local language model, or Private Evolution (always DP). See docs/text.md."),
        "pii": ("text_pii", None, "Redact personal data before training; generated texts get typed surrogates."),
        "dp": ("text_dp", None, "Differential privacy for the people of unit_column in this column only."),
        "lm": ("text_lm", None, "Options of method lm."),
        "pe": ("text_pe", None, "Options of method pe."),
        "order": ("int", 3, "n-gram order."),
        "min_token_rows": ("int", 3, "A token must appear in at least this many rows."),
        "max_copy_ngram": ("int", 8, "No rare source n-gram of this length is copied."),
        "whole_values": ("bool", False, "Generate whole labels seen in the source (nested labels)."),
    },
    "text_pii": {
        "recognizers": ("list", ["regex"], "regex (built in), {name: presidio | spacy, model}, {name: gliner, model: "
                        "<local folder>, threshold}; combined by union."),
    },
    "text_dp": {
        "epsilon": ("float", None, "Budget of this column at delta (no default)."),
        "rho": ("float", None, "Budget as zCDP rho instead of epsilon."),
        "delta": ("float", None, "delta in (0, 1e-5]."),
        "unit_column": ("column", None, "Column holding the person each text belongs to."),
        "max_texts": ("int", 4, "Texts kept per person (contribution bound)."),
        "max_tokens": ("int", 40, "ngram: tokens kept per text."),
        "max_keys": ("int", 64, "ngram: n-grams counted per person and level."),
        "clip": ("float", 1.0, "lm: per-person gradient clip norm."),
        "selection_delta_share": ("float", 0.5, "Share of delta for partition selection."),
    },
    "text_lm": {
        "model": ("str", "stub", "Local model folder (never downloaded), or stub (random tiny byte model)."),
        "lora": ("map", None, "LoRA adapters {r, alpha, targets} (needs peft)."),
        "steps": ("int", 200, "Optimiser steps."),
        "batch_size": ("int", 32, "Batch size without DP (DP uses every person each step)."),
        "lr": ("float", 0.001, "Adam learning rate."),
        "max_tokens": ("int", 64, "Model tokens kept per text."),
        "max_new_tokens": ("int", 64, "Longest generated text in model tokens."),
        "temperature": ("float", 1.0, "Sampling temperature."),
        "top_p": ("float", 0.95, "Nucleus sampling share."),
        "device": ("str", None, "cpu, cuda, cuda:1 (default: a GPU when present)."),
        "seed": ("int", 0, "Seed of the initialisation and the non-DP batches."),
        "stub_size": ("map", None, "stub: {n_embd, n_layer, n_head}."),
    },
    "text_pe": {
        "api": ("map", None, "{kind: lm, model: <folder>} or {kind: ngram, corpus: <public CSV>, column, "
                "class_column}."),
        "iterations": ("int", 4, "Voting rounds."),
        "pool": ("int", 64, "Proposals per class."),
        "threshold": ("float", 2.0, "Votes below this many noise sd are dropped."),
        "embed": ("map", None, "hash (default, data-independent) or {name: sentence-transformers, model: <folder>}."),
    },
    "pii": {
        "generator": ("email | person_name | phone | uuid | pattern", "pattern", "How identifiers are generated."),
        "pattern": ("str", None, "Shape for the pattern generator (learned when absent)."),
    },
    "binary": {
        "generator": ("none | placeholder | random", "synthesis.binary.generator", "Content of the column: NULL, a "
                      "valid tiny file of the value's MIME type padded to a length drawn from the source's length "
                      "law (random bytes for a type without a placeholder: PNG, GIF, JPEG and PDF have one), or random bytes "
                      "of such a length. Source bytes are never copied (docs/binary.md)."),
        "mime": ("str", "detected", "MIME type of every value (image/png, image/jpeg, image/gif, application/pdf, "
                 "...) instead of the one read from each value's first bytes."),
    },
    "keyed_lookup": {
        "table": ("table", None, "Reference table (mode copy, no primary key)."),
        "match": ("map", None, "Reference column -> expression of this row (OrderDate, 'USD', CurrencyCode)."),
        "value": ("column", None, "Reference column returned."),
    },
    "distribution": {
        "kind": ("fixed | categorical | uniform | normal | lognormal | poisson | date_range | sequence | empirical",
                 None, "The stated law (drawn independently of the other columns)."),
        "value": ("any", None, "fixed: the value."),
        "probabilities": ("map level -> p", None, "categorical: shares (normalised)."),
        "min": ("number", None, "uniform: lower end; others: clip below."),
        "max": ("number", None, "uniform: upper end; others: clip above."),
        "mean": ("number", None, "normal, poisson; lognormal: mean of the log."),
        "sd": ("number", None, "normal; lognormal: sd of the log."),
        "start": ("date | number", None, "date_range: first date; sequence: first value."),
        "end": ("date", None, "date_range: last date."),
        "step": ("number", 1, "sequence: increment."),
        "decimals": ("int", None, "Rounding of a float."),
        "nulls": ("number", 0, "Share of nulls."),
    },
    "scd": {
        "type": ("2", 2, "Only type 2 needs a setting (types 0 and 1 have one row per key)."),
        "natural_key": ("column", None, "The business key shared by the versions (ProductAlternateKey)."),
        "valid_from": ("column", None, "Start date of a version."),
        "valid_to": ("column", None, "End date (null on the open, current version)."),
        "stable": ("auto | list of column", "auto", "Columns repeated across versions (auto: equal on 99% of the "
                   "source's keys)."),
        "current": ("{column, value, other}", "auto", "Current flag: `value` on the open version, `other` on the rest."),
    },
    "bridge": {
        "group": ("column", None, "Column whose rows share the weights (customer)."),
        "weight": ("column", None, "Weight column."),
        "total": ("number", 1.0, "What the weights of a group sum to (1 or 100)."),
        "decimals": ("int", None, "Stored precision; the rounding remainder goes to the largest weight."),
    },
    "group_effect": {
        "column": ("column", None, "Column shared by the rows of a group (for a ratio column, its factor)."),
        "by": ("list of column | fk.col", None, "Columns that define a group (ProductKey.CategoryKey, "
               "OrderKey.OrderDate)."),
    },
    "link_affinity": {
        "match": ("[path, path]", None, "Two paths whose values match more often than chance; the link of the "
                  "second is moved (CustomerKey.GeoAreaKey, StoreKey.GeoAreaKey)."),
        "share": ("number", "learned", "Matching share to reach (default: the source's, drawn from its posterior). "
                  "A fixed share uses the share model."),
        "model": ("rows | share", "structure.link_affinity", "rows: whether a row matches is a hidden attribute "
                  "drawn with the row's other attributes, and the link is chosen to agree with it (facts whose "
                  "moved link is the partner or an extra link). share: links are moved after the rows are drawn "
                  "until the matching share is reached."),
    },
    "unique_where": {
        "columns": ("list of column", None, "Key columns."),
        "where": ("expression", None, "Rows the key applies to."),
    },
    "relationship": {
        "child": ("table", None, "Table holding the foreign key."),
        "child_key": ("column | list", None, "Foreign key column(s); a list for a composite key (may use fk.col)."),
        "parent": ("table", None, "Referenced table."),
        "parent_key": ("column | list", "parent's primary key", "Referenced key (a declared unique key for "
                       "composites)."),
        "kind": ("many_to_one | self_reference", "many_to_one", "self_reference: a parent-child hierarchy in one "
                 "table (manager of an employee)."),
        "name": ("str", "child.key->parent", "Name used in messages, `via` and `fact.anchor`."),
        "offset_from": ("column", None, "Another key into the same ordered parent (ship date from order date): "
                        "the gap is modelled."),
        "order_by": ("column", None, "Parent column that orders it (the calendar's date)."),
        "within": ("column | {column: parent column}", None, "The parent row must belong to the row's own key: "
                   "`within: subject_id` keeps a lab result's admission among its patient's admissions "
                   "(admissions.subject_id = labevents.subject_id). A link drawn outside is drawn again among the "
                   "parent rows that match, and left null when there are none. A mapping names a parent column "
                   "with another name."),
    },
    "rule": {
        "table": ("table", None, "Table the rule is on."),
        "type": ("check | derive | aggregate | cumulative", None, "check: must hold (rows redrawn); derive: "
                 "column = expression; aggregate: parent column from its children; cumulative: running balance."),
        "expr": ("expression", None, "check/derive expression (columns, fk.col paths, functions). round() and "
                 "integer derives round half away from zero (SQL: round(2.5) = 3, round(-2.5) = -3). `&` and `|` "
                 "bind tighter than comparisons: write (a > 0) & (b > 0), or a > 0 and b > 0. Text compared with "
                 "a number or a date must be a number or an ISO date ('2021-01-01'); 'true' / 'false' are "
                 "booleans."),
        "tolerance": ("number", 0, "derive: accepted absolute difference."),
        "holds": ("number in (0, 1)", 1, "derive: share of rows on which the rule holds (a soft rule: a Bayesian "
                  "mixture of the rule and its violations)."),
        "violation": ("offset | model", "offset", "soft rule: violating rows take one of the source's offsets from "
                      "the rule, or the modelled value."),
        "column": ("column", None, "aggregate/cumulative: the computed column."),
        "agg": ("count | sum | min | max | mean | exists | count_distinct", "count", "aggregate function."),
        "from": ("table", None, "aggregate: the child table."),
        "of": ("column | expression", None, "aggregate: what is aggregated."),
        "via": ("relationship name", None, "aggregate: which link when there are several."),
        "scope": ("first | last | any", None, "check: the rule holds on the first (or last) row of each group in "
                  "`order` only (an account's first transaction is a cash deposit), or on some row of each group "
                  "(any: every account has an owner; `order` optional); ties by a numeric primary key, else row "
                  "order (Prop. 1911)."),
        "by": ("column | list of columns", None, "cumulative: the group (product); scoped check: the group "
               "(usually the link to the parent)."),
        "order": ("column", None, "cumulative: the order (date); scoped check: the order that picks the first "
                  "or last row (date or numeric; optional for any, where it only breaks ties)."),
        "step": ("expression", None, "cumulative: change per row (UnitsIn - UnitsOut)."),
        "opening": ("number", "fitted", "cumulative: first value of each group."),
        "floor": ("number", "fitted", "cumulative: lowest allowed balance."),
    },
}

SYNTH_DOC = {
    "seed": "Same seed and spec give the same datasets.",
    "posterior.mode": "draw: one posterior draw of every parameter per dataset (posterior predictive synthesis); "
                      "mean: posterior means (stable test data).",
    "posterior.datasets": "Number of independent synthetic datasets (each its own posterior draw).",
    "posterior.sample_seed": "Seed of the parameter and data streams (default: seed).",
    "scale.default": "Row multiplier for entities; facts follow their anchors.",
    "scale.tables": "Per-table multipliers {table: factor}. An entity without its own factor takes the factor of the first parent it links to that has one (orders follow their customers); facts follow their anchors.",
    "segments.default_cap": "Upper bound on latent segments per table.",
    "segments.min_rows_per_segment": "Rows per segment at least (also caps the segment count).",
    "segments.tables": "Per-table segment caps {table: cap}.",
    "segments.stratify": "auto | none | {table: [key, ...]}: segments nested in the rows of small copied parents.",
    "segments.stratify_max_levels": "Largest code list used as strata without a Bayes-factor test.",
    "segments.stratify_max_cells": "Budget of rows x segments per sweep for strata.",
    "segments.attribute_strata": "auto | none | {table: column}: segments nested in an own column (only sales staff "
                                 "have quotas).",
    "segments.tie_headers": "Order headers take the segment of their customer.",
    "segments.copied_budget_cells": "Budget for one segment per row of copied tables.",
    "segments.copied_rows": "auto | {table: true}: one segment per row of a copied table.",
    "gibbs.iterations": "Sweeps of the relational segment sampler.",
    "gibbs.final_iterations": "Sweeps after merging segments.",
    "gibbs.max_final_iterations": "Upper bound when extending the final sweeps until the split R-hat of their second half <= rhat_target.",
    "gibbs.rhat_target": "Convergence target of the final sweeps (split R-hat of the log-likelihood trace, second half; the first half is burn-in after the merge).",
    "gibbs.chains": "Reserved (one chain).",
    "gibbs.merge": "Merge segments the data does not support.",
    "copula.mode": "rank | bayes | fast: sampler of the correlation matrix.",
    "copula.sample_rows": "Rows used to fit a copula.",
    "copula.iterations": "Sweeps of the copula sampler.",
    "copula.max_iterations": "Upper bound when extending the chain until it converges (every correlation: split R-hat <= rhat_target, or Monte Carlo standard error <= 0.01 on the Fisher-z scale).",
    "copula.rhat_target": "Convergence target (split R-hat); a correlation whose standard error is already below 0.01 on the Fisher-z scale passes too.",
    "copula.burn_in": "Sweeps discarded.",
    "copula.lkj_eta": "LKJ prior concentration on the correlation.",
    "copula.grid": "Grid of the rank likelihood.",
    "copula.min_rows": "Fewer rows: independence copula.",
    "copula.pooled_cells": "Budget of rows x columns^2 latent updates per sweep for the pooled copula (the one fact "
                           "tables use); it is fitted on max(2 * sample_rows, pooled_cells / p^2) rows, because a "
                           "dataset drawn from it shows the posterior spread, about 1/sqrt(rows fitted), in every "
                           "correlation.",
    "marginals.bayesian_bootstrap": "Draw continuous marginals by the Bayesian bootstrap.",
    "marginals.dirichlet_prior": "Shrinkage of a segment's categorical law to the table's.",
    "marginals.max_levels": "Levels kept per categorical (rarer ones pooled).",
    "marginals.tail_trim": "Share trimmed from continuous tails.",
    "marginals.point_mass_knots": ("Continuous columns with values holding at least 1/copula.grid of the rows (zero-inflated "
                                   "amounts, wages): give the rest of the column about copula.grid quantile knots. Off by "
                                   "default (each knot is a quantile of the data); turn it on in the spec, or per table, where "
                                   "such a column's tail matters."),
    "marginals.min_dependence_rows": "Rows away from the mode needed to model a column's dependence, in the whole table and in each segment's copula sample.",
    "marginals.fd_bf": "Bayes factor to treat a categorical dependency as functional.",
    "marginals.joint_max_levels": "Largest joint of dependent categoricals.",
    "marginals.segment_prior_rows": "Prior weight, in rows, of an entity table's marginal in each segment's marginal "
                                    "(hierarchical shrinkage; a segment of n rows keeps n / (n + a) of its own "
                                    "distribution). auto: a is estimated per column and level of the hierarchy from "
                                    "how much the segments differ (empirical Bayes, a = (1 - rho) / rho with rho the "
                                    "intra-segment correlation; Prop. 1725), so segments that really differ keep "
                                    "their laws; a number fixes a for every column. 0 with segment_floor_rows 0 = off "
                                    "(2.1 output).",
    "marginals.segment_floor_rows": "Privacy floor: every segment marginal of an entity table that "
                                    "segment_prior_mode covers (continuous columns in shape and numeric mode, every "
                                    "column in table mode) holds at least this many rows of mass, so one source row "
                                    "carries at most 1 / this of the segment's own part, plus at most 1 / (rows of "
                                    "the table or coarse group) through the parent law it is pooled with (a segment "
                                    "of n observations gets a prior weight of at least this - n; Prop. 1726). A "
                                    "policy choice like k in k-anonymity, never read from the data; 0 = no floor.",
    "marginals.segment_prior_mode": "What the segment prior shrinks: table (every column toward the parent's "
                                    "marginal), numeric (continuous columns only: numbers and dates), shape (continuous "
                                    "columns only, the parent's shape moved to the segment's median and spread, so the "
                                    "segment keeps its location; with auto, a measures how far the segments' shapes "
                                    "differ).",
    "marginals.joint_min_cramers_v": "Association that joins two categoricals.",
    "marginals.same_value_pairs": "Two categoricals over the same codes that hold equal values in at least this "
                                  "share of the rows (and at least twice the chance share) are modelled as a "
                                  "pair: the later column is drawn as \"equals the other\" or as its own value, "
                                  "so the equal share and its dependence on the other columns are kept (first "
                                  "and last care unit, billing and shipping country). 0 (default) turns it "
                                  "off; set it in the spec or per table, for example 0.5.",
    "facts.min_group_rows": "Rows below which a block borrows the coarser dimension's marginals.",
    "facts.frailty": "auto | on | off: heavy-tailed rows per parent (gamma frailty).",
    "facts.frailty_threshold": "Dispersion index above which frailty is used.",
    "facts.pairs": "Default of fact.pairs.",
    "facts.multiplicity": "Default of fact.multiplicity.",
    "facts.count_model": "Default of fact.count_model.",
    "facts.count_model_bf": "Bayes factor for the Dirichlet-process count law.",
    "facts.group_fallback": "Default of fact.group_fallback.",
    "facts.null_partner": "auto | model | drop: rows whose partner key is NULL (an optional second link) are "
                          "modelled as rows without a partner, a null level given the anchor segment (model), or "
                          "left out of the model as in 2.2 (drop). auto is model, except in stage 2 of DP mode, "
                          "where a NULL key is stage 1's noise and is left out. Not modelled (left out, as in "
                          "drop): a fact whose partner is virtual, a fact that is the parent of a nested fact, "
                          "and, with push-down, rows absent from the push-down sample.",
    "structure.link_affinity": "Default of link_affinity model (rows or share).",
    "facts.link_degree": "Default of fact.link_degree.",
    "facts.orphans": "Default of fact.orphans (drop: rows with a key that names no parent row are left out).",
    "facts.orphans_min_rows": "keep models a fact's orphan rows only when it has at least this many; fewer are "
                              "dropped (a model of a handful of rows would reproduce them).",
    "facts.null_anchor": "Default of fact.null_anchor (drop: rows whose anchor key is null are left out).",
    "facts.joint_links": "Default of fact.joint_links.",
    "facts.joint_links_bf": "Bayes factor the joint table of role-playing links must reach against independent "
                            "links to be drawn jointly (fact.joint_links: auto).",
    "facts.joint_links_max_levels": "Most joint levels (product of the links' segment counts) a group of "
                                    "role-playing links is drawn over; larger groups stay independent.",
    "facts.link_degree_min_rows": "auto gives a key a degree law only when each segment's links are spread over "
                                  "at least this many rows (Kish effective number, link-weighted); below it a few "
                                  "rows carry the links and attributes joined through the key would follow them.",
    "structure.structural_prior": "Prior probability that an unseen combination is forbidden.",
    "structure.structural_pooling": "Prior concentration of the structural weights learned from a relation's "
                                    "group-columns (zero / one / free exchangeable across them, w ~ Dirichlet(kappa * "
                                    "(pi/2, pi/2, 1 - pi)) centred on structural_prior); blocks inside a free "
                                    "group-column keep the fixed weights. Learned weights keep fully complete "
                                    "relations complete. 0 keeps the fixed weights of structural_prior (v0.8).",
    "structure.beta_prior": "Beta prior of link and occupancy rates.",
    "structure.conditional_inclusion": "auto | none: links never point at excluded parent levels.",
    "structure.inclusion_min_expected": "Expected references needed to call a level excluded (Bayes factor e^n).",
    "structure.inclusion_fk_levels": "Also test the levels of the parent's own foreign keys with up to inclusion_max_levels values (a "
                                     "product subcategory never sold online), so links never reach a parent of a "
                                     "level the source never reaches through them, also one hop further (a product category through the "
                                     "subcategory key) (G4).",
    "structure.code_links": "attributes: a link of an entity to a small copied code list (a product's subcategory, "
                             "a track's genre) is a categorical attribute of the row, drawn with its other "
                             "attributes inside its segment, so the code keeps its dependence on them; segments: the "
                             "link is chosen from the segment's share of each code row, independently of the row's "
                             "attributes (1.0).",
    "structure.code_links_max_levels": "Largest code list (copied parent rows) whose links structure.code_links "
                                       "attributes draws with the row's attributes.",
    "structure.inclusion_max_levels": "A candidate column with at most this many values is tested level by level "
                                      "(more: only null against set); performance and readability, not evidence.",
    "structure.inclusion_multiplicity": "bonferroni: each tested level needs inclusion_min_expected + log(levels "
                                        "tested for the link) expected references, so the chance of excluding any "
                                        "level by accident stays at exp(-inclusion_min_expected) however many "
                                        "levels are tested (Prop. 1786); none: inclusion_min_expected per level "
                                        "(2.2).",
    "structure.participation": "auto | none: hurdle on the share of parents without children.",
    "structure.participation_unique": "Fill parents left without children also for a link inside a unique key "
                                      "(one disposition per account and type): a row moved to an empty parent "
                                      "cannot repeat such a key (Prop. 1914). false: such links are not repaired "
                                      "(2.3).",
    "uniqueness.mh_sweeps": "Sweeps of the unique-key sampler.",
    "uniqueness.grain": "auto | none: unique keys of two foreign keys become grains.",
    "uniqueness.free_parent_repair": "auto | off: rows the unique-key sampler cannot place get a parent drawn by the "
                                     "link model among the parents whose key is still free for the row (one owner "
                                     "per account); off: uniformly over all parents (2.x) (Prop. 1880).",
    "uniqueness.stratum_relabel": "on | off: rows the unique-key sampler cannot place because the key also holds "
                                  "the table's stratum column (one owner more than there are accounts) take another "
                                  "level of that column when every key and rule of the table then holds; off leaves "
                                  "them duplicated and reported (2.3) (Prop. 1918).",
    "uniqueness.rake_rounds": "Rounds of raking for rule cells.",
    "trees.max_depth": "auto | int: deepest hierarchy level generated.",
    "trees.frailty": "auto | on | off: branching heterogeneity in trees.",
    "text.order": "n-gram order of text columns.",
    "text.min_token_rows": "Rows a token must appear in.",  # nosec B105
    "text.max_copy_ngram": "Longest rare source n-gram allowed in output.",
    "text.backoff_strength": "Back-off weight of the n-gram model.",
    "text.max_retries": "Retries before a text value is replaced.",
    "rules.max_rejection_rounds": "Redraw rounds for rows that fail a check rule.",
    "rules.late": "enforce | report: check rules that read an aggregate column (directly or through a link) are "
                  "enforced after the aggregates by redrawing the rows that break them; report: only counted "
                  "(2.x) (Prop. 1881).",
    "rules.categorical_repair": "on | off: a row that still breaks a check rule after rules.max_rejection_rounds gets, "
                                "for a categorical column the rule reads, a level that makes every attribute rule hold, "
                                "drawn with its frequency among the valid rows of the row's segment; off: the row is "
                                "kept and counted (Prop. 1890).",
    "rules.derived_link_rules": "on | off: an entity's check rule that reads a link and a column derived from its "
                                "modelled attributes (a date offset from another date) is enforced by redrawing the "
                                "attributes, like a rule on the attributes themselves; tables without such a rule are drawn "
                                "as before; off: 2.3 (link rules naming a modelled column are checked only when rows "
                                "are redrawn for attribute rules or keys) (Prop. 1917).",
    "rules.scope_any_relabel": "on | off: a group that a scope: any rule over the table's stratum column finds "
                               "without a satisfying row gets one of its free rows relabelled with a satisfying "
                               "level (Prop. 1915); off: the group is left and reported.",
    "rules.donor_fill": "off | on: a fact row that still breaks a check rule or unique key after "
                        "rules.max_rejection_rounds takes the modelled attributes of a valid row of its latent segment "
                        "that keep its rules and keys (its keys and links stay its own): 8 donors of its segment "
                        "(any valid row when the segment has none), then 8 of all valid rows; a row no donor fits "
                        "is removed or counted as before; off: the row is removed or counted as before (Prop. 1916). "
                        "An entity row (an order header) that still breaks a check rule after the rejection rounds "
                        "and the categorical repair takes, the same way, the modelled attributes of a valid row "
                        "that keep its rules and the table's unique keys; its derived dates are recomputed from "
                        "its own links; a row no random donor fits takes the first valid row, in random order "
                        "(its segment's first), whose attributes keep its rules, when they read no group-level "
                        "column (Prop. 1919).",
    "generator": "Default generator plug-in of every table's attribute columns (a table's own `generator` wins): "
                 "copula (Bayesian Gaussian copula, relsynth 1.0), independent, cart, or an installed plug-in.",
    "generator_selection.mode": "off | auto | trial: how each table's generator is chosen when the table names "
                                "none. off: synthesis.generator. auto: rules on the table's rows, column kinds and "
                                "compute, from published comparisons. trial: fit, sample and score every candidate "
                                "on the real data and keep the best (fewest failed privacy items, then the highest "
                                "scorecard share). Not allowed in differential privacy mode. See docs/generators.md.",
    "generator_selection.seeds": "Seeds per candidate in trial mode (1 to 10): synthesis.seed, then the next ones.",
    "generator_selection.candidates": "Generators trial and auto may choose from (default: every installed one).",
    "compute.preset": "cpu | gpu-auto | gpu-single | gpu-multi, or a preset of compute.file: the devices generator "
                      "plug-ins may use. The default engine is CPU-only; see docs/compute.md.",
    "compute.file": "A compute.yaml with more presets (relative to the spec).",
    "compute.overrides": "Expert settings that replace the preset's fields: device, gpus, devices, backend, precision, "
                         "batch_size, memory_limit, threads, fallback.",
    "workers": "auto | an integer >= 1: processes the fit, the sample and the assessment may use (docs/runtime.md). "
               "auto (default) is the CPUs this process may run on (its CPU affinity and a container's CPU limit). The "
               "same seed gives the same data with any number.",
    "streams": "keyed | sequential: keyed (default) gives every independent job (a table's attribute fit, a segment's "
               "copula, a partition of a fact) its own random stream keyed by labels that name it, so jobs run in "
               "parallel with the same output for any number of workers; sequential is the single fitting stream of "
               "2.3 and earlier (with runtime.executor none it reproduces the 2.3 draws).",
    "runtime.executor": "auto | none | local | process | spark: auto (default) generates the facts in partitions "
                        "(docs/runtime.md), in this process with one worker or without fork (Windows, macOS) and in a "
                        "pool of forked worker processes with more; none samples in one process as relsynth 1.0 to 2.3; local runs the partitions in this "
                        "process, process in a pool of worker processes, spark as the tasks of a Spark job. The same "
                        "seed gives the same data with auto, local, process or spark and any number of workers "
                        "(none draws as 2.3 did, so its data differ).",
    "runtime.workers": "Worker processes (process) or tasks at once (spark); default: synthesis.workers (process) or "
                       "the Spark context's default parallelism.",
    "runtime.partition_rows": "Fact rows per partition (about); part of the output's identity: change it and the "
                              "draws change.",
    "runtime.start": "process executor: fork (default on Linux), spawn or forkserver.",
    "runtime.master": "spark executor: the master URL when no Spark session is active (default local[workers]).",
    "privacy.suppress_small_counts": "Counts below this are suppressed in the diagnostics bundle; a binary column's "
                                     "length shared by fewer values is only released as its power-of-two bin.",
    "binary.generator": "Content of binary columns (images, files), default placeholder: none keeps NULL (2.1); placeholder writes a valid "
                        "tiny file of the value's MIME type padded with zero bytes to a length drawn from the "
                        "source's length law (never longer than the suppress_small_counts-th longest source value), and random bytes for a "
                        "type without a placeholder (PNG, GIF, JPEG and PDF have one); random writes random bytes "
                        "of such a length. Never copies source bytes; changes only the binary columns "
                        "(docs/binary.md).",
    "privacy.near_copy": "auto: redraw entity rows that sit closer to a real row than that row's nearest distinct "
                         "real neighbour (tables the distance check covers, up to near_copy_max_rows rows); off. "
                         "A distance rule, not a privacy guarantee (docs/privacy.md).",
    "privacy.near_copy_ratio": "A synthetic row is a near copy when its distance to its nearest real row is below "
                               "this times that row's nearest-distinct-neighbour distance.",
    "privacy.near_copy_rounds": "Redraws of a near copy before it is kept and counted in the sample log.",
    "privacy.near_copy_max_rows": "Largest entity table the near-copy guard runs on (it compares every synthetic "
                                  "row with every distinct real row, in memory-bounded blocks; time grows with the "
                                  "square of the rows).",
    "privacy.dp": "Differential privacy mode: unit, epsilon or rho, delta, public_tables, public, max_degree, "
                  "spec_is_public and expert keys; validated by relsynth.dp (docs/dp.md). Off when absent.",
    "pushdown.mode": "auto | on | off: fit eligible fact tables from exact statistics computed where the data lives "
                     "(row counts, rows per key and key pair, distinct keys, rank-score sums) and a uniform sample "
                     "for their attribute models, instead of loading them. auto: facts with at least min_rows rows; "
                     "on: every eligible fact; off: load every table.",
    "pushdown.min_rows": "Rows from which auto mode pushes a fact table down.",
    "copula.mh_steps": "Metropolis steps per sweep of the correlation sampler (copula.mode bayes).",
    "copula.mcse_z": "Fixed-width rule of the copula chain: a correlation whose Monte Carlo standard error on the "
                     "Fisher-z scale is at most this passes the convergence test (Jones et al. 2006).",
    "marginals.discrete_int_max": "Integer columns with at most this many distinct values are modelled as discrete.",
    "marginals.max_obs": "Observations kept per continuous marginal (a seeded subsample above it).",
    "marginals.fd_sample_rows": "Rows of the seeded subsample on which functional dependencies are tested.",
    "facts.frailty_min_rows": "Rows of a segment needed to estimate its dispersion (frailty).",
    "facts.occupancy_z": "facts.pairs auto: a pair fact is an occupancy (each pair present or absent) when the "
                         "z score of its pair repeats is below this ...",
    "facts.occupancy_min_expected": "... and at least this many repeats are expected under Poisson.",
    "facts.dp_count_sweeps": "Gibbs sweeps of the Dirichlet-process count law's conditional draw.",
    "facts.segment_totals": "auto: the rows of a link with a count model are spread over the parent segments so "
                            "that each segment's total follows the sum of its parents' counts (a Metropolis-"
                            "Hastings kernel on the rows' parent segments, Prop. 1783), so small segments keep "
                            "the source's count law; off: segments drawn from the link's segment weights alone "
                            "(2.2 draws).",
    "facts.segment_total_sweeps": "Sweeps (one proposal per row) of the facts.segment_totals kernel.",
    "facts.dp_count_start": "Start of the DP count law's conditional draw: draw (i.i.d. counts brought to the total, "
                            "so rare large counts are reachable; Prop. 1782) or balanced (every count near the "
                            "mean, 2.2 draws, which can never reach a count above the largest pair sum).",
    "rules.rake_max_levels": "Rule cells: a column with more levels is not raked.",
    "rules.rake_max_cells": "Rule cells: largest joint table raked.",
    "rules.balance_floor": "auto: a running balance (cumulative rule with an outflow column) that is negative on "
                           "a share p of its source rows gets the floor 0 when the synthetic running sum would be "
                           "negative on more than 2 p of rows, i.e. when the floor matches the source's share of "
                           "negative rows better (Prop. 1787; never negative in the source: always a floor); off: "
                           "only never-negative balances get the floor (2.2).",
    "repair.pair_tries": "Degree-preserving swaps tried per repeated pair or self-link before the pair is dropped.",
    "repair.constraint_rounds": "Redraw rounds of entity rows that break a check rule or a unique key.",
    "repair.thin_rounds": "Rounds of anchor thinning (participation of facts).",
    "repair.tree_redraws": "Redraws of a hierarchy that breaks a depth or cycle rule.",
    "repair.unique_code_rounds": "Redraw rounds of identifier codes until they are distinct.",
    "repair.participation_rounds": "Rounds that move rows away from parents the participation hurdle leaves empty.",
    "repair.occupancy_rounds": "Redraws that give every parent its mandatory first row in occupancy facts.",
    "detection.group_effect_share": "A group effect holding on fewer source groups than this share is reported.",
    "detection.scd_stable_share": "SCD2 stable auto: columns equal across versions on at least this share of keys.",
    "detection.scd_wellformed_share": "SCD2: below this share of source closed latest versions ending after their start, "
                                      "the source's own version lengths (signs included) are kept.",
    "detection.scd_max_versions": "Largest number of versions per key modelled exactly (more are pooled).",
    "evaluation.thresholds": "Fixed tolerances of the scorecard by name (ks, tvd, auc, ...; see the table below). "
                             "Each limit is the larger of its tolerance and its sampling limit.",
    "evaluation.assoc_max_rows": "Rows sampled for the association metrics.",
    "evaluation.discriminator_rows": "Rows sampled per side for the discriminator AUC.",
    "evaluation.privacy_check": "Run the quick membership privacy check after `relsynth run` / `relsynth.run` (a proxy "
                                "release fitted on a third of a sample of people; docs/privacy.md). Never changes "
                                "the synthetic data.",
    "evaluation.privacy_check_people": "People sampled for the quick privacy check (a third fit the proxy, a third "
                                       "are unseen, a third are the attacker's reference).",
    "evaluation.score.weights": "Weights of the overall score {fidelity, utility, privacy, integrity}: non-negative, "
                                "summing to 1 (null: 0.25 each). The overall score is their weighted geometric mean "
                                "(docs/metrics.md, Score and grade).",
    "evaluation.score.bands": "Lowest overall score of each grade {A, B, C, D, E}, falling strictly (null: 90, 80, "
                              "70, 60, 50; below E is F).",
    "evaluation.score.gates": "Highest grade when a gate is hit {privacy_fail, integrity_fail, privacy_missing}; a "
                              "grade A-F or null to turn the gate off (null: D, C, C).",
    "evaluation.score.privacy_context": "Release context of the privacy report the score judges (internal, partner, "
                                        "public or one the privacy config defines).",
    "per_table": "Per-table settings {table: {copula: {...}, marginals: {...}, text: {...}}}.",
    "settings_file": "A settings file merged under this block (a path relative to the spec, or preset:fast / "
                     "preset:thorough). The spec's own keys win. See docs/settings.md.",
    "scenario": "The scenario of `scenarios` applied to every dataset (null: the fitted model as it is). "
                "`relsynth run --scenario NAME` and `FittedModel.sample(scenario=...)` choose one per run.",
    "scenarios": "What-if scenarios {name: {description, interventions: [...]}}: scale, shares, marginal, "
                 "intensity and degree interventions applied while a dataset is sampled (docs/scenarios.md).",
    "pushdown.sample_rows": "Rows of a pushed-down fact sampled (seeded, uniform) for its attribute models; the "
                            "relational model always uses every row through the statistics.",
}

# synthesis keys whose value is a free map (table names) or may be a map
FREE = {"privacy.dp", "scale.tables", "scenarios", "scenario", "segments.tables", "segments.stratify", "segments.attribute_strata", "segments.copied_rows",
        "compute.overrides", "per_table", "evaluation.thresholds"}
# keys normalise() adds (a normalised spec written back, e.g. by `doctor --apply`, still
# validates); the keys of the engine's internal plan (anchor_link, virtual, unit, _refs,
# ...) are not accepted from a spec
INTERNAL = {"relationship": {"composite"}, "fact": {"anchor_key", "partner_key"}, "spec": {"_base_dir", "_ir_version"}}

NESTED = {("spec", "source"): "source", ("spec", "target"): "target", ("table", "fact"): "fact",
          ("fact", "header"): "header", ("column", "text"): "text", ("text", "pii"): "text_pii", ("text", "dp"): "text_dp",
          ("text", "lm"): "text_lm", ("text", "pe"): "text_pe", ("column", "pii"): "pii", ("column", "binary"): "binary",
          ("column", "distribution"): "distribution", ("table", "scd"): "scd", ("table", "bridge"): "bridge",
          ("table", "generator"): "generator", ("table", "sequence"): "sequence", ("table", "series"): "series",
          ("sequence", "window"): "sequence_window", ("sequence", "states"): "sequence_states"}
LISTS = {("table", "dimensions"): "dimension", ("table", "group_effects"): "group_effect",
         ("table", "link_affinity"): "link_affinity", ("table", "partial_unique"): "unique_where",
         ("spec", "relationships"): "relationship", ("spec", "rules"): "rule"}


def _hint(k, allowed):
    m = difflib.get_close_matches(str(k), list(allowed), n=1, cutoff=0.6)
    return f" (did you mean '{m[0]}'?)" if m else f" (allowed: {', '.join(sorted(allowed))})"


def _check(obj, kind, where, errs):
    if not isinstance(obj, dict):
        return
    allowed = S[kind]
    for k, v in obj.items():
        if k in INTERNAL.get(kind, ()):
            continue
        if k not in allowed:
            errs.append(f"{where}: unknown key '{k}'{_hint(k, allowed)}")
            continue
        if (kind, k) in NESTED and isinstance(v, dict):
            _check(v, NESTED[(kind, k)], f"{where}.{k}", errs)
        elif (kind, k) in LISTS and isinstance(v, list):
            for i, x in enumerate(v):
                _check(x, LISTS[(kind, k)], f"{where}.{k}[{i}]", errs)
        elif kind == "column" and k == "lookup" and isinstance(v, dict):
            _check(v, "keyed_lookup", f"{where}.lookup", errs)


def _check_synth(obj, defaults, pre, errs):
    for k, v in (obj or {}).items():
        key = f"{pre}{k}"
        if key in FREE:
            continue
        if k not in defaults:
            errs.append(f"synthesis.{key}: unknown key{_hint(k, defaults)}")
            continue
        if isinstance(defaults[k], dict) and isinstance(v, dict):
            _check_synth(v, defaults[k], key + ".", errs)


def check_keys(raw):
    """Unknown keys anywhere in a raw (or normalised) spec, with hints."""
    from .spec import DEFAULT_SYNTHESIS
    errs = []
    if not isinstance(raw, dict):
        return ["the spec must be a mapping"]
    _check({k: v for k, v in raw.items() if k != "synthesis"}, "spec", "spec", errs)
    for t, T in (raw.get("tables") or {}).items():
        if not isinstance(T, dict):
            continue
        _check(T, "table", f"tables.{t}", errs)
        for c, cs in (T.get("columns") or {}).items():
            if isinstance(cs, dict):
                _check(cs, "column", f"tables.{t}.columns.{c}", errs)
        for i, u in enumerate(T.get("unique") or []):
            if isinstance(u, dict):
                _check(u, "unique_where", f"tables.{t}.unique[{i}]", errs)
    for i, r in enumerate(raw.get("relationships") or []):
        _check(r, "relationship", f"relationships[{i}]", errs)
    for i, r in enumerate(raw.get("rules") or []):
        _check(r, "rule", f"rules[{i}]", errs)
    _check_synth(raw.get("synthesis"), DEFAULT_SYNTHESIS, "", errs)
    return errs


def reference_tables():
    """Markdown tables of every key, generated from the schema."""
    from .spec import DEFAULT_SYNTHESIS
    titles = {"spec": "Top level", "source": "`source`", "target": "`target`", "table": "`tables.<name>`",
              "fact": "`tables.<name>.fact`", "header": "`fact.header`", "dimension": "`tables.<name>.dimensions[]`",
              "column": "`tables.<name>.columns.<name>`", "text": "`columns.<name>.text`",
              "text_pii": "`text.pii`", "text_dp": "`text.dp`", "text_lm": "`text.lm`", "text_pe": "`text.pe`",
              "pii": "`columns.<name>.pii`", "binary": "`columns.<name>.binary`", "keyed_lookup": "`columns.<name>.lookup` (keyed)",
              "distribution": "`columns.<name>.distribution`", "scd": "`tables.<name>.scd`",
              "bridge": "`tables.<name>.bridge`", "group_effect": "`tables.<name>.group_effects[]`",
              "link_affinity": "`tables.<name>.link_affinity[]`", "unique_where": "`unique[]` (filtered key)",
              "relationship": "`relationships[]`", "rule": "`rules[]`", "sequence": "`tables.<name>.sequence`", "series": "`tables.<name>.series`",
              "sequence_window": "`sequence.window`", "sequence_states": "`sequence.states`"}
    out = []
    for kind, keys in S.items():
        out += [f"### {titles.get(kind, kind)}", "", "| Key | Type | Default | Meaning |", "|---|---|---|---|"]
        for k, (ty, df, doc) in keys.items():
            d = "" if df is None else f"`{df}`"
            cell = (ty.replace("|", "\\|"), doc.replace("|", "\\|"))
            out.append(f"| `{k}` | {cell[0]} | {d} | {cell[1]} |")
        out.append("")
    out += ["### `synthesis`", "", "| Key | Default | Meaning |", "|---|---|---|"]

    def walk(d, pre):
        for k, v in d.items():
            if isinstance(v, dict) and f"{pre}{k}" not in FREE:
                walk(v, f"{pre}{k}.")
            else:
                doc = SYNTH_DOC.get(pre + k, "").replace("|", "\\|")
                out.append(f"| `{pre}{k}` | `{v}` | {doc} |")
    walk(DEFAULT_SYNTHESIS, "")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(reference_tables())
