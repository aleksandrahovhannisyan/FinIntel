# Corporate Financial Performance Intelligence (FinIntel)

**University Machine Learning Project — Research Report Draft**

## Abstract

FinIntel is an end-to-end machine learning research project that investigates whether historical annual financial information can help predict the subsequent financial performance of publicly listed companies. Rather than using an existing processed financial dataset, the project collects and parses raw annual SEC Form 10-K filings, validates financial facts, builds a company-period panel, engineers financial indicators, compares supervised and unsupervised methods, and visualizes results through an interactive dashboard.

The collected panel contains 7,470 validated company-period records from 1,423 distinct companies for fiscal years 2019–2025. Of these, 3,808 observations have the sequential annual revenue information required for supervised prediction. The strongest extended-feature model for revenue-decline ranking during historical development was logistic regression, with an observation-weighted average precision of 0.5257 compared with 0.4910 for a persistence baseline. Ordinary revenue-growth regression was substantially affected by extreme target values; a bounded symmetric growth target was therefore evaluated separately. The results indicate modest predictive signal and important limitations, rather than independently validated forecasting accuracy.

## 1. Research questions and objectives

1. Can historical annual revenue, profitability, liquidity and other financial variables predict next-year revenue growth?
2. Can financial indicators help rank companies by the likelihood of subsequent revenue decline?
3. Do historical lag features and industry categories improve predictive performance?
4. Can unsupervised methods identify distinct financial profiles and unusual observations?

The project demonstrates a complete data science workflow: web scraping, raw-data extraction, quality assurance, exploratory analysis, feature engineering, supervised modeling, unsupervised modeling, model evaluation, explainability and interactive presentation.

## 2. Data acquisition

### 2.1 Source and sample

The source is the SEC EDGAR filing archive and issuer submission metadata. The collector obtains a company ticker snapshot, constructs a seeded company queue, discovers eligible annual Form 10-K reports, and downloads the primary Inline XBRL documents. The study covers fiscal years 2019–2025, with a fixed filing-information snapshot cutoff of 16 December 2026. Financial-industry SIC codes from 6000 through 6999 are excluded to reduce comparability problems between financial and non-financial businesses. The resulting sample is not intended to be representative of all companies.

Collection uses Python, Requests, BeautifulSoup, pandas and NumPy. It applies a minimum interval between requests, stops upon HTTP 403 or 429 responses, and stores report-level checkpoints and logs. The original collector is designed to save compressed HTML documents, extracted raw facts and per-report structured outputs to Google Drive. This enables interrupted scraping to resume from saved results.

### 2.2 Extraction and financial fact selection

A report is parsed for Inline XBRL numeric facts and associated contexts and units. The extractor converts supported numerical transformations, applies scale and sign, and checks the reporting entity. It selects consolidated USD facts associated with the relevant fiscal reporting period, rather than mixing unrelated periods or segment-level facts. Flow variables use an annual duration window; balance sheet variables use a period-end instant.

Financial fact aliases are mapped to standardized variables, including revenue, net income, operating income, assets, equity, liabilities and operating cash flow. A fact marked as missing or conflicting is not treated as zero. The exported panel preserves the chosen tag, extraction status and source filing URL.

### 2.3 Dataset coverage

| Measure | Count |
|---|---:|
| Validated company-period records | 7,470 |
| Distinct companies | 1,423 |
| Original exported columns | 58 |
| Supervised-learning labeled records | 3,808 |
| Labeled companies | 1,039 |
| Quarantined records in Phase II | 0 |
| Records flagged for financial review | 648 |

| Fiscal year | Records |
|---|---:|
| 2019 | 421 |
| 2020 | 651 |
| 2021 | 1,127 |
| 2022 | 1,271 |
| 2023 | 1,290 |
| 2024 | 1,336 |
| 2025 | 1,374 |

The changing number of observations across years reflects data availability and sampling. It should not be interpreted as market-wide company growth.

## 3. Data cleaning and exploratory analysis

The panel was checked for duplicate company-period identifiers, invalid dates, invalid extraction statuses and nonfinite numeric values. No duplicate keys remained in the supplied panel. Missing and conflicting facts were preserved as missing.

Selected financial variables displayed substantial missingness: gross profit (50.39%), research expenses (50.32%), inventory (44.66%), cost of revenue (39.06%), capital expenditure (29.93%), cash (20.74%), total liabilities (18.42%) and revenue (14.97%). These differences can reflect reporting conventions or extraction limitations; a missing value is not evidence of a zero balance.

The accounting consistency audit compares assets with liabilities plus equity. A relative gap greater than 5% is a review flag rather than definitive proof of incorrect data. Other flags capture nonpositive assets or negative revenue. The 648 flagged rows were retained for transparency rather than silently discarded. The source reports should be reviewed before making substantive claims about those records.

Exploratory analysis includes financial distributions, year and industry coverage, and Spearman rank correlations. Revenue is highly skewed, so logarithmic scales are used for descriptive visualization where appropriate.

## 4. Feature engineering and target definitions

### 4.1 Features

Phase III uses 16 initial numeric features. Phase IV expands these to 38 numeric features and adds an industry category based on the two-digit SIC prefix. Financial indicators cover:

- Net, operating and gross profit margins.
- Return on ending assets and ending equity (ROA and ROE).
- Current ratio, liabilities-to-assets and cash-to-assets.
- Operating cash flow, capital expenditure and R&D relative to revenue.
- Asset turnover, logarithmic company size and free cash flow.
- Current revenue growth.
- Prior-year financial indicators, changes, two-year growth, historical growth mean and volatility, and scaled profit changes.

Ratios requiring positive denominators are set to missing if their denominators are invalid. Historical features only use previous annual filings available at the current filing date, with annual period-gap checks. The supervised feature allowlists exclude future outcomes, company identifiers, source URLs and filing-date labels. Median imputation, missingness indicators, quantile transformations and categorical encoding are fitted within each training window.

### 4.2 Prediction targets

Let R(t) denote current annual revenue and R(t+1) the next annual revenue. Current revenue must be positive and the next revenue nonnegative. Adjacent annual periods must be present.

**Ordinary revenue growth:** g = (R(t+1) − R(t)) / R(t).

**Revenue decline classification:** y = 1 if g < 0, otherwise y = 0.

**Symmetric revenue growth:** s = 2(R(t+1) − R(t)) / (R(t+1) + R(t)). With positive current and nonnegative next revenue, s lies between −2 and 2. This is a different target scale and its MAE cannot be directly compared with ordinary growth MAE.

## 5. Machine learning methods and validation

Phase III compares regression and classification algorithms including regularized linear models, KNN, decision trees, random forests, Extra Trees, support vector machines, gradient boosting and logistic regression. Simple historical persistence and target median/prior baselines establish reference performance.

Phase IV compares original and extended features through ridge regression, SVR, Extra Trees, quantile gradient boosting, logistic regression, histogram gradient boosting and XGBoost. XGBoost was present in the Colab run. The strongest configurations are selected by MAE for regression and average precision (AP) for classification. Regression additionally reports median absolute error, RMSE and R²; classification additionally reports ROC-AUC, accuracy, precision, recall, F1 and balanced accuracy.

### 5.1 Temporal protocol

Random train/test splitting would risk mixing future information with earlier forecasts. The initial chronological model-selection stage contains 531 training observations and 929 validation observations. At the final Phase III cutoff of 1 January 2025, the selected configurations are refitted on 2,112 historical labeled observations whose targets were already available. The test set contains 730 later filing observations and is held out from Phase III model selection. Training and validation periods have materially different decline rates; therefore, accuracy alone is not sufficient for comparing models.

Phase IV uses only historical outcomes available prior to the same cutoff and three expanding-window folds. The folds validate 1,042 observations in total (115, 792 and 135 observations); fold scores are averaged with weights proportional to validation size. No new independent holdout is evaluated after Phase III, and Phase IV results must be described as development performance rather than fresh test performance.

## 6. Results

### 6.1 Original Phase III test regression

| Model | MAE | Median AE | RMSE | R² |
|---|---:|---:|---:|---:|
| Selected Gradient Boosting (depth 2) | 1.6116 | 0.1206 | 16.6557 | −5.4775 |
| Median baseline | 0.7623 | 0.1201 | 6.5622 | −0.0055 |
| Persistence baseline | 5.1322 | 0.1079 | 110.2096 | −282.6094 |

Ordinary growth is represented as a fraction; a median absolute error of 0.1206 corresponds to approximately 12.1 percentage points. The large MAE and RMSE relative to median error indicate severe error concentration. The selected model underperformed the median baseline on the held-out test. This negative result is important and should not be hidden.

### 6.2 Original Phase III test classification

| Model | AP | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|---:|
| Persistence baseline (validation-selected) | 0.4884 | 0.6382 | 64.93% | 0.5690 |
| Extra Trees (strongest learned configuration) | 0.4988 | 0.6320 | 61.23% | 0.5457 |
| Prior baseline | 0.3959 | 0.5000 | 60.41% | 0.0000 |

Extra Trees slightly improves AP relative to persistence but does not consistently improve other metrics. The results are evidence of modest predictive ranking signal, not a sufficiently reliable financial-risk prediction system.

### 6.3 Phase IV historical development

| Target | Extended-feature model | Weighted validation score | Comparison baseline |
|---|---|---:|---:|
| Ordinary growth, MAE (lower better) | Quantile Gradient Boosting | 1.8646 | Median: 1.8673 |
| Symmetric growth, MAE (lower better) | Quantile Gradient Boosting | 0.2661 | Median: 0.2692 |
| Revenue decline, AP (higher better) | Logistic Regression | 0.5257 | Persistence: 0.4910 |

The original-feature logistic model achieves historical AP of approximately 0.4434. Adding historical and industry features improves this metric to 0.5257, a difference of roughly 0.0823 absolute AP. The improvement over persistence is more modest, about 0.0347 AP. Ordinary and symmetric regression likewise show only small improvements over the median baseline. The largest 1% of ordinary-growth errors account for 85.85% of total absolute error in the historical diagnostic analysis.

The extended logistic and quantile boosting models are therefore research candidates, not independently verified production models.

## 7. Unsupervised learning and interpretation

One most-recent available record per company prior to 1 January 2025 is used for the historical profile analysis. This gives 1,307 companies, avoiding overrepresentation of companies with more annual filings.

K-Means, hierarchical clustering and DBSCAN are compared. The selected full-coverage clustering is K-Means with two groups: 1,061 and 246 companies. PCA is used to visualize the feature representation in two dimensions; the first two principal components explain approximately 52.7% of its variance. Isolation Forest flags 66 unusual profiles (approximately 5%, consistent with its specified contamination parameter). These profiles are statistical anomalies, not evidence of fraud, bankruptcy or poor management. Cluster meaning may reflect missingness patterns and reporting differences as well as economic characteristics.

Permutation importance is used on historical validation data to explore feature dependence; it is not evidence of causality.

## 8. Dashboard and reproducibility

The final offline HTML dashboard contains four sections: project overview, company explorer, model evaluation, and historical company profiles. It embeds the annual financial records and provenance links, the original test results, development comparisons, clustering and anomaly indicators. It displays historical analysis rather than issuing live forecasts.

The execution order is:

1. Data collection notebook (originally named `untitled.ipynb`).
2. `02_Data_Cleaning_and_EDA.ipynb`.
3. `03_Machine_Learning.ipynb`.
4. `04_Model_Diagnostics_and_Optimization.ipynb`.
5. `05_Final_Dashboard_and_Interpretation.ipynb`.

Phase II to V output folders contain the cleaned financial panel, labeled observations, quality reports, model metrics, feature lists, predictions, historical profiles, saved research model pipelines, and final HTML dashboard. Record package versions, retain the raw-data archive and logs, and do not commit confidential credentials or unreviewed large raw archives to a public repository.

## 9. Limitations and future work

- The sampling frame excludes financial-industry SIC codes, and a ticker snapshot may underrepresent historical delisted companies.
- Missing facts and conflicting tags reduce feature reliability and may correlate with sector or reporting style.
- Annual frequency limits the ability to forecast short-run changes.
- Small prior revenues can produce very large growth rates, and extreme results may reflect real business events or extraction limitations.
- The Phase III test scores show that baselines are difficult to outperform; the Phase IV improvements are historical development estimates. A fresh, not previously examined future holdout is needed before claiming independent generalization.
- Industry categories and macroeconomic conditions change over time. Future research may include historically available industry classifications, macroeconomic indicators, quarterly data and stricter source-report audits.
- Classification scores are not calibrated probabilities, anomaly flags are not diagnoses, and the dashboard is not designed for investment decision-making.

## 10. Conclusion

FinIntel demonstrates a substantial reproducible, end-to-end financial data science workflow using raw public filings, not a pre-cleaned dataset. The project combines structured extraction, longitudinal data management, forecasting, clustering, anomaly detection, dimensionality reduction and an interactive dashboard. Its key scientific result is that added historical features yield modest development improvements, while distribution shift, missingness and extreme revenue changes remain major limitations. The appropriate conclusion is a useful academic prototype and a well-documented experimental pipeline, with further independent validation required.

## Sources and implementation evidence

- SEC EDGAR archived Form 10-K filings: original URLs preserved in the collected records and accessible through the dashboard’s company tables.
- SEC ticker snapshot and submission metadata: `https://www.sec.gov/files/company_tickers.json`, `https://data.sec.gov/submissions/`; collected in Phase I.
- Project Data Collection, EDA, ML, Diagnostics and Dashboard notebooks and their generated outputs.
- Numerical results in this report use the uploaded Colab-generated dashboard, not a separate local reproduction. Collection-method details derive from the original scraping notebook. The number and interpretation of clusters and PCA variance follow the project’s historical profile output and screenshots.

*Draft for review: add the official course name, team member names, instructor, required submission format and any professor-specific evaluation criteria before submitting.*
