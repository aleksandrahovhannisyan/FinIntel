# FinIntel — Corporate Financial Performance Intelligence

An end-to-end academic machine learning project utilizing SEC 10-K financial filings: web scraping, Inline XBRL extraction, data quality assurance, financial feature engineering, chronological evaluation, clustering and anomaly detection, and Joblib-based model inference.

## Quick start — no retraining

1. Unpack this archive and open a terminal in the repository root.
2. Create a Python environment with the same Python version recorded in `environment.json`.
3. Install dependencies: `python -m pip install -r requirements.txt`.
4. Launch Jupyter (install `notebook` if not already installed) and open `notebooks/06_Model_Inference.ipynb`. Run all cells; select a ticker in Section 2 to change the demonstration.
5. Open `phase_05_outputs/Corporate_Financial_Intelligence_Dashboard.html` in a browser; it does not need a web server or retraining.

The models are experimental. Load only the Joblib files you trust. Joblib files are version-sensitive; do not silently retrain if loading fails.

## Repository structure

| Folder | Purpose |
|---|---|
| notebooks/ | Six notebook stages, in order |
| data/ | Extracted company-period CSV, plus a small raw-filing sample when available |
| phase_02_outputs/ | Validated panel, labels, quality audit, feature metadata |
| phase_03_outputs/ | Original held-out test and validation results, profiles, saved learned pipelines |
| phase_04_outputs/ | Historical walk-forward results and optimized model candidates |
| phase_05_outputs/ | Standalone dashboard from the exact Colab run |
| phase_06_outputs/ | Saved no-training inference example |
| docs/ | Project report draft |

The existing notebook path conventions are preserved so predictions can run directly from the supplied serialized pipelines. Run notebooks 02–06 from the repository root or notebooks folder. Notebook 01 is the original Google Colab collector (requires Google Drive and your own SEC contact email entered via getpass); it should not be rerun for the supplied snapshot.

## Data and methodology

The original panel contains 7,470 annual observations from 1,423 companies (2019–2025). The cleaned panel has 3,808 labeled next-year growth observations. The pipeline extracts SEC financial facts, retains provenance and missing/conflicting statuses, and validates chronology. Training labels are constrained to dates on which outcomes were known. Original test performance and later development metrics are kept separate.

Phase IV selected extended quantile gradient boosting for ordinary and symmetric growth, and extended logistic regression for decline classification. Learned models were not consistently better than baselines on the initial holdout. The Phase IV candidates have not received a fresh independent test. The possible anomaly flags are descriptive, not evidence of fraud or insolvency.

For exact run results, see the CSV and JSON exports, the dashboard, and `docs/FinIntel_Project_Report.md`. The report is a draft; verify university attribution and requirements before submission.

## Data provenance and storage

The financial values come from SEC Form 10-K documents; the exported panel preserves source URLs and extraction status. Large original HTML/XBRL archives and collection logs remain in the original Google Drive collection folder; this ZIP contains only a small raw evidence sample if accessible. Keep that complete archive privately for reproducibility. Review the package for personal information before public publication. No credentials should be committed.

## Usage notes

The dashboard reports historical analysis; the inference notebook demonstrates reusing saved fitted pipelines, not independently validated financial forecasts. Missing data, changing sample composition, distribution shift, and extreme percentage growth limit generalization.
