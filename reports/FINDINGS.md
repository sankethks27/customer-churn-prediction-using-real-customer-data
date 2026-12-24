# Findings — Customer Churn Prediction

## Data and cohort
3,150 real UCI telecom customer records with 14 columns and no missing cells; 495 churn labels (15.71%) and 2,655 non-churn. Retained 300 repeated complete rows because no unique customer ID exists. Grouped 2,785 exact nine-input profiles (18 conflicting-label groups), avoiding overlapping input profiles. Development: 2,521 records/397 churners; test: 629 records/98 churners. No temporal/customer identity validation possible.

## Model selection (development only)
| Model | Mean CV AP |
|---|---:|
| Random forest leaf=1 | 0.8861 |
| Gradient boosting depth=3 | 0.8687 |
| K-nearest neighbors | 0.8611 |
| Balanced random forest leaf=3 | 0.8547 |
| Gradient boosting depth=2 | 0.8411 |
| Balanced logistic regression | 0.7590 |
| Logistic regression | 0.7581 |
| Decision tree depth=5 | 0.7270 |
| Prior baseline | 0.1575 |

Random Forest (220 trees, leaf size 1, sqrt feature subsampling) wins mean grouped five-fold AP. Pooled development OOF AP 0.8888. Fixed threshold 0.17 maximizes OOF F2 within the prespecified precision ≥0.50 rule (OOF precision 63.28%, recall 94.21%). Threshold not selected using test. This is a recall-focused example; actual business costs unknown.

## Held-out results
AP 0.9068 vs prior baseline 0.1558; ROC-AUC 0.9815; Brier 0.0422 vs baseline 0.1315; log loss 0.1333. Raw model score is not calibrated individual probability.

| Decision | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Selected threshold 0.17 | 93.16% | 71.32% | 93.88% | 0.8106 | 494 | 37 | 6 | 92 | 129 |
| Default threshold 0.50 | 93.00% | 82.14% | 70.41% | 0.7582 | 516 | 15 | 29 | 69 | 84 |
| Majority baseline | 84.42% | 0* | 0% | 0 | 531 | 0 | 98 | 0 | 0 |

*Baseline precision undefined without positive flags; reporting convention zero.

Lower threshold detects 23 additional actual churners with 22 additional false positives, 45 extra flags. This is an operational trade-off, not measured retention benefit. Tuned F2 0.8829, balanced accuracy 93.45%, specificity 93.03%.

## Interpretation and capacity
Post-evaluation permutation importance: complaint indicator leads (AP decrease 0.224), then average seconds/call (0.113), call frequency (0.110), call seconds (0.078). Associations do not imply causation; derived and correlated variables can share reliance.

| Fixed ranking capacity | Selected records | Actual churners captured | Precision@K | Recall@K |
|---|---:|---:|---:|---:|
| 5% | 32 | 32 | 100.0% | 32.7% |
| 10% | 63 | 58 | 92.1% | 59.2% |
| 20% | 126 | 91 | 72.2% | 92.9% |
| 30% | 189 | 98 | 51.9% | 100.0% |

Historical test ranking only; 32/32 does not guarantee future precision. Ties use source row order. No treatment response is observed.

## Sensitivity and limitations
Adding status (pre-outcome active/non-active code) to the same algorithm improves grouped CV AP from 0.886 to 0.907, and held-out AP from 0.907 to 0.932. Primary model deliberately excludes status because it may proxy already-observed inactivity; this sensitivity check is not a new model selected from test. Among 475 test records active at the feature snapshot (20 churners), primary AP is 0.777. This is a subgroup, not a new trained active-only design.

Age group excluded from primary model but proxy effects remain. Test age groups 1 and 5 have zero positive labels, so recall is undefined. Group 5 has 6 flags among 37 non-churners; cannot generalize to fairness because groups are small and protected attributes unavailable. No temporal/customer ID, no individual future calibration, no campaigning cost or causal intervention outcome. Real outreach should require consent and randomized tests measuring incremental retention and costs, customer experience and opt-outs. No punitive automated decisions.
