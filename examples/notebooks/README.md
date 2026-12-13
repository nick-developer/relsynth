# Sample notebooks

Two notebooks walk through a whole synthesis on public data: fit, synthesise, look at the synthetic
tables, score and grade them, and read the privacy results.

| Notebook | Data | What it shows | Time on 4 cores |
|---|---|---|---|
| [healthcare_synthea.ipynb](healthcare_synthea.ipynb) | Synthea 1K sample: 1,163 generated patients, 18 linked tables (Apache-2.0, MITRE; SDV's copy) | A many-table database with dates, codes and claims; the calibrated quality report; the quick privacy check | see the notebooks job |
| [banking_ibm_aml.ipynb](banking_ibm_aml.ipynb) | IBM Transactions for Anti-Money Laundering, HI-Small (Altman et al. 2023; CDLA-Sharing-1.0): the first 100,000 transfers and the banks and accounts they touch | Transfers between accounts with business rules; the full privacy audit (`relsynth privacy`) scored into the grade | see the notebooks job |

Both data sets are generated or simulated: no real person or customer is in them. Each notebook uses the
specification the weekly benchmark uses (`bench/specs/`), written from the data set's own documentation.

## Run them

From a clone of the repository:

```shell
pip install -e ".[bench,benchmark,parquet]" jupyterlab
cd examples/notebooks
jupyter lab
```

- The data is downloaded on first use, checked against a pinned SHA-256, and kept in `bench/.cache/`.
- The banking data is on Kaggle: create an API token on your Kaggle account page and set it in the
  `KAGGLE_API_TOKEN` environment variable before you start Jupyter. `NB_TRANSFERS` sets the subsample size
  (default 100000).
- Outputs (synthetic CSV files, quality and privacy reports) go to `nb-out/<notebook>/`, or to the folder
  in `NB_WORK`.

The `notebooks` workflow runs both every week and keeps the executed notebooks as an artifact.

## Where next

- [Getting started](../../docs/getting-started.md) does the same on your own database from the command line.
- [Reading the score](../../docs/reading-the-score.md) explains every number of the score and grade.
- [Known limitations](../../docs/known-limitations.md) lists what this alpha does not do well yet.
