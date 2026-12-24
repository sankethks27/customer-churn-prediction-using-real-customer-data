# Data dictionary

## Original dataset and cleaned column names
Original file has 14 columns, including the churn target. No actual person/customer identifier appears in the CSV. Preserve archive bytes.

| Source column | Cleaned column | Meaning |
|---|---|---|
| Call Failure (double space in raw) | call_failures | Number of call failures |
| Complains | complains | 0=no complaint, 1=complaint |
| Subscription Length (double space in raw) | subscription_length | Months of subscription |
| Charge Amount (double space in raw) | charge_amount | Ordinal charge code, actual range 0–10 (not currency) |
| Seconds of Use | seconds_of_use | Total seconds of calls |
| Frequency of use | frequency_of_use | Total call count |
| Frequency of SMS | frequency_of_sms | Text message count |
| Distinct Called Numbers | distinct_called_numbers | Distinct called numbers count |
| Age Group | age_group | Ordered age code 1 younger to 5 older; excluded |
| Tariff Plan | tariff_plan | 1 pay-as-you-go, 2 contractual |
| Status | status | 1 active, 2 non-active; excluded from primary model |
| Age | age | Source numeric age code/value (15,25,30,45,55), one-to-one with age group; excluded |
| Customer Value | customer_value | Provider-calculated value with unspecified formula/units; excluded |
| Churn | churn | Month-12 class target, 1 churn, 0 non-churn |

All features are described as first-nine-month attributes; some such as subscription length are accumulated as of feature snapshot. No current value or exact calendar is asserted. Raw source column spacing is normalized explicitly in src/prepare.py.

## Primary model schema
Nine raw fields required for scoring: call_failures, complains, subscription_length, charge_amount, seconds_of_use, frequency_of_use, frequency_of_sms, distinct_called_numbers, tariff_plan. These use nonnegative whole numbers; subscription positive, complaint 0/1, tariff 1/2, observed charge 0–10. Extra columns ignored by feature construction. Derived features:
- average_seconds_per_call = seconds_of_use / frequency_of_use when count >0, otherwise 0. Missing denominator would yield missing rather than assume zero.
- no_calls = 1 if frequency_of_use=0 else 0; missing frequency stays missing.

The fixed model uses 11 engineered features, excluding all labels, row_id/profile_group, status, age, age_group, customer_value. The sensitivity variant adds status only. Six skewed count/usage columns are log1p-transformed and all fitted numeric columns standardized within the training fold after median imputation. Source has no missing cells.

## Lineage and processed files
- row_id: one-based source row number, not real customer ID.
- profile_group: integer ID for an identical nine-raw-input vector, computed without target; no overlap across train/test/folds.
- split: development or test.
- cv_fold: 0–4 for development validation fold, −1 for test.
- cleaned_customers.csv: all records with normalized names, row/group IDs, split and fold.
- development_customers.csv and test_customers.csv: source-derived records with lineage and label.
- development_features.csv and test_features.csv: engineered model feature vectors with label and lineage.
- prediction_input_example.csv: first 10 actual test records by row ID, no label.

## Report schemas
- raw_missingness: source column, missing count and percent.
- profile_group_audit: profile_group, rows, churners, distinct outcome labels.
- split_summary: split, rows, non_churn, churn, churn_rate, unique_profiles.
- cv_split_summary: fold, training/validation counts and validation positives.
- development_usage_summary: label-stratified medians/means/counts; development_churn_by_*: group, counts, churners and observed churn rate.
- model_comparison: candidate name/kind, average and SD AP across folds, mean ROC-AUC/Brier/log loss, selected flag.
- cv_fold_metrics: candidate and fold counts, AP, ROC-AUC, Brier, log loss.
- cv_predictions: candidate, fold, row_id, profile_group, actual_churn, OOF score.
- oof_threshold_search: threshold, accuracy, balanced accuracy, precision, recall, F1/F2, specificity, TN/FP/FN/TP, flagged count/share, precision eligibility and selected flag.
- test_predictions: row_id/profile_group and audit age/status/tariff, actual label, primary score, prediction at selected threshold, prediction at 0.50, prior baseline score, status sensitivity score, outcome (TN/FP/FN/TP).
- test_decision_comparison and classification_report: classification metrics with confusion counts/report.
- test_roc_curve/test_pr_curve: held-out score-derived diagnostic curves (ROC initial threshold may be infinity).
- test_metrics_by_*: actual group, customers/positives, observed positive rate, flagged/rate, confusion counts, precision, recall, false positive rate, mean score. Undefined rates blank (zero denominator).
- test_calibration_bins: equal-width score bins, customers, mean score, observed churn rate. Not calibrated probabilities.
- permutation_importance: feature, mean AP decrease when shuffled, repeat SD.
- fixed_capacity_ranking: target fraction, ceil-size selection, actual positives, precision@K, recall@K, lift against test prevalence.
- status_sensitivity_cv/status_sensitivity.json: same selected algorithm with prior status added, same splits; active-only primary test diagnostics.
- prediction_output_example.csv: row ID, raw churn_score, threshold, predicted_churn (0 or 1).
- data_quality/model_metrics/model_metadata JSON: source hashes, cohort counts, selection, threshold, estimator metrics and feature schema.
