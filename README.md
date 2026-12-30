# Project 09 — Customer Churn Prediction

## Project Results

### Customer Churn Prediction Dashboard

![Customer Churn Prediction](reports/customer_churn_prediction_overview.png)

**Phase 21 | Data Science Portfolio Projects | Intermediate**

A reproducible classification project on real UCI telecom records: grouped train/test and cross-validation splits, class imbalance, feature engineering, logistic/tree/KNN/ensemble models, threshold selection, held-out evaluation, score diagnostics and reusable scoring.

## Start here
1. Open **reports/Customer_Churn_Prediction.html** in a browser to see the complete executed notebook and charts (no Python needed).
2. Open **reports/customer_churn_prediction_overview.png** for the dashboard.
3. Open **notebooks/Customer_Churn_Prediction.ipynb** in JupyterLab to work through the analysis.
4. The untouched UCI ZIP and original CSV are already included in **data/original/**. No more dataset downloads or account required.

## Dataset and objective
Iranian Churn [Dataset] (2020), UCI Machine Learning Repository, https://doi.org/10.24432/C5JW3Z ; https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset ; CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. The publisher describes 3,150 customer records of a real Iranian telecom company, usage features aggregated over the first nine months and churn labels at the end of month 12 (three-month planning gap). The actual file is 3,150 rows × 14 columns (13 features plus target); churn=1 is positive. There are 495 churn rows, 2,655 non-churn; no missing cells. Exact raw download and extracted CSV have SHA-256 digests in data/source_manifest.json. No synthesized customers.

Business objective: classify and rank historical customer records exhibiting later churn, evaluate precision/recall/capacity trade-offs, and propose retention experiments. This is not a deployed current customer risk model or treatment-response predictor.

## Windows setup — PowerShell
Extract the complete ZIP. Open the extracted **Customer_Churn_Prediction_Project_09** folder in VS Code or PowerShell. Python 3.12 recommended (tested 3.12.16).

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m jupyterlab

If py launcher is unavailable but python works, use python -m venv .venv. Select the notebook in notebooks and choose the Python 3 / virtual environment kernel; Kernel → Restart Kernel and Run All Cells. No standalone jupyter command or environment activation is required. Packages need internet to install, not to access data. If kernel isn't listed, register:

    .\.venv\Scripts\python.exe -m ipykernel install --user --name churn09 --display-name "Python (Project 09)"

Then select that kernel. Linux/macOS: use python3 -m venv .venv and .venv/bin/python instead.

## Reproduce from scripts

    .\.venv\Scripts\python.exe run_project.py
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

This regenerates all source-derived CSVs, grouped splits/folds, candidate metrics/OOF scores, threshold search, final classifier, test scores and decisions, sensitivity/diagnostic reports, charts, and scoring example. Model comparison may take a minute or more depending on hardware. The delivered notebook was executed through in-process IPython with real saved outputs (external kernel sockets unavailable in build environment); Windows JupyterLab UI was not tested. To regenerate executed notebook and HTML using normal Jupyter:

    .\.venv\Scripts\python.exe -m src.build_notebook --execute

## Reuse the classifier

    .\.venv\Scripts\python.exe -m src.predict --input data/processed/prediction_input_example.csv --output reports/prediction_output_example.csv

The example contains ten real held-out records, labels removed. Require nine snake_case historical input columns (see DATA_DICTIONARY.md), finite nonnegative integer codes/counts; subscription_length >0, complains 0/1, tariff_plan 1/2, observed charge_amount 0–10. Optional unique row_id is passed through. The script derives average_seconds_per_call and no_calls. It outputs raw churn_score, fixed threshold, and predicted_churn flag. Raw score is NOT calibrated personal probability. Use compatible measurement window/definitions. Do not use identified customer information in this project. Only deserialize trusted joblib artifacts and use the matching scikit-learn version 1.8.0. Digest checks corruption, not trust.

## Verified actual results
| Metric | Result |
|---|---:|
| Original customer records | 3,150 |
| Churn / non-churn | 495 / 2,655 |
| Overall churn rate | 15.71% |
| Complete identical repeated rows | 300 |
| Unique core feature profiles | 2,785 |
| Development / grouped test | 2,521 / 629 |
| Test churn / non-churn | 98 / 531 |
| Raw primary inputs / features | 9 / 11 |
| Candidate configurations / CV folds | 9 / 5 |
| Selected classifier | Random Forest (220 trees, min leaf 1) |
| Mean validation AP | 0.8861 |
| OOF-selected threshold | 0.17 |
| Held-out average precision | 0.9068 |
| Held-out ROC-AUC | 0.9815 |
| Tuned-threshold accuracy | 93.16% |
| Tuned-threshold precision | 71.32% |
| Tuned-threshold recall | 93.88% |
| Tuned-threshold F1 | 0.8106 |
| Tuned-threshold F2 | 0.8829 |
| True positives / false positives | 92 / 37 |
| True negatives / false negatives | 494 / 6 |

Selection rule: maximize mean grouped CV AP. Select threshold maximizing pooled development OOF F2 subject to at least 50% precision. The constraint and recall priority are illustrative, not a validated economic decision rule. At threshold 0.50, flag 84 records and detect 69 churners; at the selected 0.17, flag 129 and detect 92. Majority baseline predicts no churners, achieving 84.42% accuracy but zero recall.

## Why the design is conservative
There are no unique customer IDs/dates in the actual CSV. Keep all exact repeats because they may be separate customers, but ensure identical vectors of the nine primary input fields are together across splits/folds. No time-holdout or unseen-customer identity guarantee is possible. Drop age/age group, opaque customer_value and prior status from model inputs; status is first-nine-month information as documented but may proxy known inactivity. Report status sensitivity and active-only results separately. No test-driven model/threshold selection, no synthetic oversampling. Not a deployed probability model, no campaign economics or fairness validation.

## Folder map

    Customer_Churn_Prediction_Project_09/
    ├── README.md, requirements.txt, run_project.py
    ├── DATA_DICTIONARY.md, METHODOLOGY.md, LEARNING_AND_PORTFOLIO.md
    ├── data/
    │   ├── ATTRIBUTION.md, source_manifest.json
    │   ├── original/
    │   │   ├── iranian_churn_dataset.zip
    │   │   └── Customer Churn.csv
    │   └── processed/
    │       ├── cleaned_customers.csv
    │       ├── development_customers.csv, test_customers.csv
    │       ├── development_features.csv, test_features.csv
    │       └── prediction_input_example.csv
    ├── notebooks/Customer_Churn_Prediction.ipynb
    ├── src/ (prepare, model, predict, visualize, build_notebook)
    ├── models/
    │   ├── churn_classifier_pipeline.joblib
    │   └── model_metadata.json
    ├── reports/
    │   ├── Customer_Churn_Prediction.html
    │   ├── customer_churn_prediction_overview.png
    │   ├── FINDINGS.md, data_quality.json, model_metrics.json
    │   ├── raw_missingness.csv, profile_group_audit.csv, split_summary.csv, cv_split_summary.csv
    │   ├── development_* summaries
    │   ├── model_comparison.csv, cv_fold_metrics.csv, cv_predictions.csv
    │   ├── oof_threshold_search.csv, test_predictions.csv, test_decision_comparison.csv
    │   ├── classification_report.csv, test_pr_curve.csv, test_roc_curve.csv
    │   ├── test_calibration_bins.csv, permutation_importance.csv
    │   ├── test_metrics_by_* tables, fixed_capacity_ranking.csv, top_50_holdout_scores.csv
    │   ├── status_sensitivity.json, status_sensitivity_cv.csv
    │   ├── prediction_output_example.csv, tested_environment.json, test_results.txt
    │   └── figures/ (eleven detail PNGs)
    └── tests/test_project.py

Read the accompanying methodology and findings. Retain dataset credit and license. Use for educational learning and follow consent/ethical guidance before any actual outreach.

## Live Application

[Launch Customer Churn Prediction App](https://sanketh-customer-churn-prediction-using-real-customer-data.streamlit.app/)
