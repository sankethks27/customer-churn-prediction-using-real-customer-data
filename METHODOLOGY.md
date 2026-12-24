# Methodology and validation

## Scope and cohort
The UCI source describes real telecom records aggregated over nine months and labels at month 12. No actual dates/IDs are provided, so this is a within-cohort retrospective grouped holdout, not temporal future-market testing. Target churn=1. Dataset has 3,150 rows × 14 columns; 495 positive, 2,655 negative, 15.71% prevalence; no missing cells. Actual charge_amount max 10 despite documentation 0–9. Preserve raw archive and extracted CSV and all rows.

## Repeated profiles and group split
300 repeated complete rows, 314 repeats when ignoring outcome across all original features. Exact rows may represent different customers. Retain them; don't assume they are mistakes, and don't silently resolve conflicting labels. Group by the exact nine primary input fields without label; 2,785 groups, 365 rows beyond first profile, 18 conflicting-label groups, largest group 16. Use the first of five StratifiedGroupKFold splits with shuffle=True, seed 42 as the held-out set. Development = 2,521 (397 churners); test = 629 (98 churners). Create 5 development validation folds with seed 17. Group disjointness across train/test and each fold blocks exact input overlap. No claim to fully resolve identity or correlated different profiles. Stratification uses labels to balance splits, not as features.

## Feature policy and preprocessing
Choose 9 raw behavioral/account features, derive average call seconds (0 when no calls) and no-call indicator. Exclude labels/IDs and age/age group, customer value (formula unspecified), and status (documented pre-outcome, but proxies already inactive customers; no claim of confirmed leakage). Keep age/status for diagnostic analysis only. No synthetic oversampling. Fit median imputation within each fold; log1p six skewed usage columns and scale all numerical inputs inside a pipeline. Compare balanced and unweighted classification variants. For scoring, reject invalid nonnumeric input and unknown coded complaint/tariff/charge values. Model expects the original measurement definitions.

## Candidate model search
Nine fixed variants:
1. DummyClassifier class prior.
2. Logistic regression C=1.
3. Logistic regression C=1, class_weight=balanced.
4. Decision tree max_depth=5, min_samples_leaf=10.
5. 15-neighbor KNN, distance weights.
6. Unweighted random forest 220 trees, min_samples_leaf=1, max_features=sqrt.
7. Random forest 220 trees, min_samples_leaf=3, sqrt, balanced_subsample.
8. Gradient boosting 160 trees, depth=2, learning_rate=.05.
9. Gradient boosting 160 trees, depth=3, learning_rate=.05.

Seed 42 where applicable; single numerical thread in fitting. Evaluate primarily average precision (mean precision weighted by recall increases; not trapezoidal PR-AUC) across five stratified group folds; tie-break by candidate name. Report ROC-AUC, Brier and log loss as secondary. No exhaustive search. Select one primary classifier then refit on all development.

## Threshold selection and final evaluation
For the chosen candidate, pool its OOF scores (each development row scored while held out of its fold). Search 0.05–0.95 in increments .01, require at least one flag and precision >=0.50. Maximize F2 = 5 × precision × recall / (4 × precision + recall), with tie-break higher recall, precision, higher threshold. If none eligible, maximize F2 without precision restriction and disclose it. Here eligible criterion met. This is a pre-set teaching/business preference for detecting churners, not economic optimality. Reusing development folds for model/threshold selection can inflate development scores; heldout remains separate. Fixed threshold 0.17 from development.

Evaluate refit classifier on untouched test once; also compare default 0.50 and predetermined prior baseline with majority decision. AP/ROC-AUC and Brier/log loss are threshold-independent. Accuracy, balanced accuracy, precision, recall, specificity, F1, F2 and confusion counts reflect decisions. Precision = TP/(TP+FP); recall = TP/(TP+FN); specificity = TN/(TN+FP). Accuracy on imbalanced data can be misleading. ROC-AUC measures ranking discrimination, AP emphasizes positive detection. Brier is mean squared score error. Forest predict_proba is uncalibrated. Report equal-width score-bin reliability with counts. No calibration or threshold fitting on test.

## Diagnostics and responsible use
Permutation importance on test: five feature shuffles, AP drop; not causality and correlated features may substitute. Fixed ranking capacities 5/10/20/30%, ceil(n × fraction), ties by source row ID. Precision@K and recall@K are historical detection results, not campaign impact. Audit age/status/tariff-group counts/rates/confusion; undefined rates blank; groups with small or zero positives cannot support fairness conclusions. Age excluded, proxies remain.

Status sensitivity: same selected algorithm with documented prior status added, same groups/folds/holdout, descriptive AP comparison only. Report active-only subgroup of primary holdout; no model re-selection. Real retention outreach may need a separately defined active customer cohort and temporal validation. Raw Customer Value not treated as monetary benefit, since formula/units unclear.

Any outreach ideas are hypotheses for randomized, consent-based measurement of incremental retention, costs, opt-outs and customer experience. No intervention assignment/outcome or margin data; model does not predict response or justify harmful discrimination or automated decisions. No claims of current generalization or calibrated risk. Require fresh time-stamped data, privacy review, fairness assessment, calibration, monitoring and controlled evaluation before deployment.
