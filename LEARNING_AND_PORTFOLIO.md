# Study and portfolio guide

## Suggested five-day plan
1. Inspect the unchanged dataset, audit duplicate profiles and class balance. Explain the nine-month features and subsequent three-month label gap.
2. Engineer average seconds per call/no-call flags; explain excluded features and leakage risks. Explore training-only rates and usage.
3. Compare logistic regression, decision tree, KNN, random forest, gradient boosting, and baseline with grouped validation. Interpret average precision rather than relying on accuracy.
4. Tune the threshold on OOF scores and examine held-out confusion, recall/precision, subgroup errors, score reliability and permutation importance.
5. Run the reusable CSV scoring example and automated tests. Write a portfolio summary with source attribution and limitations.

## Portfolio summary
Built a supervised churn classification pipeline using 3,150 real Iranian telecom records. Designed a grouped split to prevent identical core feature profiles crossing folds, compared nine model configurations with five-fold grouped CV, and selected Random Forest by AP. Chose an illustrative recall-focused decision threshold using OOF predictions only. On 629 held-out records, AP 0.907, ROC-AUC 0.982, recall 93.9% and precision 71.3% (92 of 98 churners found). Delivered source data, executed notebook, fitted model, scoring CLI, evaluation reports, dashboard and tests. Historical educational results, not deployed campaign impact.

## Interview questions
- Why is the target evaluated after the feature window?
- Why retain exact repeated rows yet group them? What is impossible to prove without customer IDs?
- Why is 84% baseline accuracy misleading? Compare AP, ROC-AUC, F1, F2.
- How can using a scaler fitted on test data leak information?
- Why exclude status, calculated customer value, age and IDs? What does the status sensitivity test show?
- Why select a classifier by validation AP and a threshold by OOF F2? Why not tune on test?
- What are TP, FP, FN, TN? What trade-off occurs at 0.17 vs 0.50?
- What is score reliability? Why isn't Random Forest raw predict_proba a calibrated individual probability?
- What is permutation importance and why isn't it causal?
- How would you measure incremental retention from an offer with a randomized experiment?
- Why do small subgroup counts and missing demographics limit fairness assessment?
- How would you validate a new time-stamped dataset before deployment?
