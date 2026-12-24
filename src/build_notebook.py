"""Create, execute and export the project notebook with genuine outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 09 — Customer Churn Prediction
## Supervised classification on real telecom customer records

**Business question:** Which customer records exhibit behavioral patterns associated with churn at a later outcome date, and how can a retention team prioritize a limited outreach effort?

**Source:** Iranian Churn (2020), UCI Machine Learning Repository, [dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), [DOI](https://doi.org/10.24432/C5JW3Z), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original downloaded archive and original CSV are bundled unchanged.

The publisher describes a 12-month study: input attributes aggregated during the first nine months, a three-month planning gap, and churn labels at month 12. Each record represents a customer. The actual CSV has no customer ID, dates, customer contact details, response to offers or campaign costs. It has 3,150 records and 14 columns including the target. This project is a retrospective educational classification exercise, not a current deployed retention system."""),
md("""## 1. Load and audit the source
The source CSV has nonstandard column spacing; use a deterministic renaming map. Keep the original archive for local regeneration. Add row_id (one-based source row) exclusively for traceability: it is not a real source customer ID.

The source is imbalanced. Inspect missing values, raw repeats, source codes and the unique-feature groups."""),
code("""from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from IPython.display import display,Image,Markdown
root=Path.cwd()
if not (root/"src/prepare.py").exists(): root=root.parent
if not (root/"src/prepare.py").exists(): raise RuntimeError("Open the notebook in its extracted project root or notebooks folder.")
sys.path.insert(0,str(root))
from src.prepare import read_raw,prepare,make_features,INPUTS,FEATURES,TARGET,ID,GROUP
from src.model import fit_and_save
from src.predict import load_trusted_model,predict_rows
from src.visualize import main as make_charts
pd.set_option("display.max_columns",20)
def chart(name):display(Image(filename=str(root/"reports/figures"/name),width=1050))
raw,clean,train,test,quality=prepare()
print("Raw shape:",raw.shape)
display(raw.head())
display(pd.read_csv(root/"reports/raw_missingness.csv"))
print("Source missing cells:",quality["missing_cells"])
print("Additional identical complete rows:",quality["full_duplicate_rows"])
print("Churn classes:",raw.Churn.value_counts().to_dict())
print("Observed charge code range:",quality["empirical_charge_amount_min"],"to",quality["empirical_charge_amount_max"])"""),
md("""## 2. Keep duplicate profiles together
Exact repeated rows may describe distinct people, because actual IDs are absent. Do not assert that duplicate rows are fraudulent or delete them automatically. Keep all records and group identical vectors of the nine primary raw input features, independently of churn. A group can contain conflicting labels: behavior is not a perfect deterministic predictor.

Use the first fold from seeded 5-split StratifiedGroupKFold as a roughly 20% holdout. On development only, create five further stratified group folds (seed 17). No identical primary feature profile can appear on both sides of a split/fold. This controls exact profile leakage, but cannot establish distinct individuals or a temporal holdout because IDs/dates are not present.

Only target-independent grouping is used. No test labels are used for model comparison or threshold selection beyond the stratification procedure."""),
code("""display(pd.read_csv(root/"reports/split_summary.csv"))
display(pd.read_csv(root/"reports/cv_split_summary.csv"))
print("Unique core input profiles:",quality["unique_model_input_profiles"])
print("Rows beyond first identical core profile:",quality["repeated_core_feature_rows"])
print("Core profiles with conflicting outcome labels:",quality["groups_with_conflicting_labels"])
assert set(train[GROUP]).isdisjoint(test[GROUP])
assert train.groupby(GROUP).cv_fold.nunique().eq(1).all()
print("Group leakage checks: PASS")"""),
md("""## 3. Feature selection and construction
Use nine primary inputs: call failures, complaint indicator, subscription months, ordinal charge code, call seconds, call count, SMS count, distinct called numbers and tariff type. Derive average seconds per call (zero when count is zero, separately mark no-call indicator).

Do not use the outcome, row ID or profile group as features. Exclude age and age group for the primary model; report age-group diagnostics after evaluation. Exclude prior account status because it may represent already-observed inactivity (the provider describes it as a pre-outcome feature, so it is not proven leakage). Compare a separate status-inclusive sensitivity model later. Exclude customer value because its calculation is not documented in sufficient detail. These choices are conservative and made before model selection. Note the actual file contains charge code 10, despite the publisher's 0–9 summary; preserve it, not silently cap it."""),
code("""features=make_features(train)
print("Raw primary input columns:",INPUTS)
print("Engineered inputs:",FEATURES)
display(features.head(8))
display(features.describe().T)
assert features.columns.tolist()==FEATURES
assert not any(c in features for c in [TARGET,ID,GROUP,"age","age_group","status","customer_value"])
assert features.loc[train.frequency_of_use.eq(0),"average_seconds_per_call"].eq(0).all()
print("Zero-call records in full cohort:",quality["zero_call_frequency_rows"])"""),
md("""## 4. Exploratory Data Analysis (development only)
The minority class is approximately 16% of records. A classifier that always predicts non-churn can score roughly 84% accuracy while identifying no churners. Compare complaint rates, tariff rates, prior status, and usage characteristics in development. These are observed associations, not causes. Raw counts and rates include retained identical customer profiles. The status comparison is descriptive only."""),
code("""for c in ["complains","tariff_plan","status"]:
    print(c)
    display(pd.read_csv(root/f"reports/development_churn_by_{c}.csv"))
display(train.groupby(TARGET)[INPUTS].median().T.rename(columns={0:"Non-churn median",1:"Churn median"}))
print("Development churn prevalence:",round(train.churn.mean(),4))"""),
md("""## 5. Train and compare classification algorithms
Use a fitted scikit-learn pipeline inside each validation fold: impute numeric values using the training median; log1p-transform skewed usage variables; standardize numeric and coded features. Actual source has no missing cells. Do not fit any preprocessing outside its fold.

Compare nine fixed candidates: a class-prior baseline, logistic regression with/without class weighting, decision tree, distance-weighted KNN, two random forest variants, and two gradient boosting configurations. Class imbalance is addressed by considering weighted models and threshold tuning rather than synthetic records.

Rank models by mean five-fold grouped **average precision** (AP); it summarizes precision–recall operating points. AP is not trapezoidal area under a PR curve. Also report ROC-AUC, Brier score and log loss. Model selection is based on development folds only, not test accuracy."""),
code("""comparison,folds,sweep,pred,importance,metrics,status_report=fit_and_save(train,test)
make_charts()
display(comparison.round(4))
display(folds.loc[folds.model.eq(metrics["selected_model"])].round(4))
print("Selected model:",metrics["selected_model"])
chart("01_class_balance_and_split.png")
chart("02_development_churn_rates.png")
chart("03_development_usage_distributions.png")
chart("04_grouped_model_comparison.png")"""),
md("""## 6. Choose an operational classification threshold
A score of 0.50 is a convention, not necessarily a business-optimal threshold. Use only pooled out-of-fold scores for the selected model from development. Search threshold 0.05 through 0.95 in increments of 0.01. Choose highest F2 score among thresholds with at least 50% precision and at least one flag. F2 weights recall more than precision (beta=2). The 50% precision floor and recall emphasis are illustrative business choices, not economics proven by this dataset. The threshold is fixed before scoring test records. Test labels never select the threshold. Candidate choice and threshold reuse development CV, so reported development scores may be optimistic; test remains separate."""),
code("""t=metrics["selected_threshold"]
table=sweep[sweep.selected]
display(table.T)
print(f"Selected threshold: {t:.2f}")
print("Precision constraint met on development:",metrics["oof_precision_constraint_met"])
chart("05_oof_threshold_selection.png")"""),
md("""## 7. Final test-set model evaluation
Refit the selected preprocessing and classifier on all development records and evaluate once on the grouped holdout. Report discrimination (AP and ROC-AUC), accuracy, balanced accuracy, precision, recall, F1, F2, and confusion counts. Compare threshold 0.50, the fixed selected threshold, and the predetermined majority-class baseline.

TP = actual churn flagged; FP = non-churn incorrectly flagged; FN = churn missed; TN = non-churn correctly not flagged. Precision is the fraction of flags that are true churners; recall is the fraction of true churners identified. Neither predicted flag nor strong model score means a customer definitely will churn."""),
code("""display(pd.DataFrame([metrics["test_score_metrics"],metrics["baseline_test_score_metrics"]],index=["Selected classifier","Prior baseline"]).round(4))
display(pd.DataFrame(metrics["test_decisions"]).T.round(4))
display(pd.read_csv(root/"reports/classification_report.csv",index_col=0).round(4))
chart("06_test_roc_and_precision_recall.png")
chart("07_confusion_matrices.png")"""),
md("""## 8. Explain and check score reliability
Permutation importance shuffles one engineered feature at a time on the already-held-out test sample, repeats five times, measures decrease in AP. Correlated features share information; independent shuffling may produce improbable combinations. Importance is model reliance, not evidence that changing the feature causes churn.

Compare equal-width score bins with observed churn rates, and Brier score (mean squared probability error, lower is better). Forest predict_proba is a raw model score and is not claimed calibrated. Bin sample sizes matter. No probability calibration is fitted here; do not fit calibration using the test labels."""),
code("""display(importance.round(4))
display(pd.read_csv(root/"reports/test_calibration_bins.csv").round(4))
chart("08_permutation_importance.png")
chart("09_score_reliability.png")"""),
md("""## 9. Ranking and outreach capacity
Evaluate fixed top 5%, 10%, 20% and 30% fractions by score (ceiling of record count, tie-break by source row ID). This describes which actual churners the classifier ranks high in this historical test cohort. Precision at K = fraction of selected records with churn label; recall at K = fraction of actual churners captured; lift = precision at K / test prevalence.

Use the scores to design a **hypothesis** for consent-based outreach or service improvement, not to automatically restrict service or charge different prices. Predictions do not establish responsiveness to an offer. No campaign outcomes, treatment assignment, revenue, incremental margin or consent are observed. Any future campaign should be randomized against a control and evaluated for incremental retention, costs, customer experience and opt-outs."""),
code("""display(pd.read_csv(root/"reports/fixed_capacity_ranking.csv").round(4))
display(pred[[ID,"actual_churn","score","predicted_churn","outcome"]].sort_values(["score",ID],ascending=[False,True]).head(12).round(4))
chart("10_fixed_capacity_ranking.png")"""),
md("""## 10. Check subgroup errors and status sensitivity
Age group is not part of the primary inputs, but other features may be proxies. Inspect group counts, flag rates, precision, recall and false-positive rates after evaluation; report undefined denominators as missing. This is not a demographic fairness validation: small or zero-event groups prohibit stable estimates.

Prior status can be legitimate pre-outcome information per UCI, yet already-inactive records are different from currently active customers. Fit a sensitivity variant of the same selected algorithm adding status, retaining the same profile groups/folds/split. Compare its validation and held-out AP descriptively; do not replace the primary model using held-out performance. Evaluate primary scores among active-at-feature-snapshot records separately; this is only a subgroup, not a separately trained active-customer model."""),
code("""display(pd.read_csv(root/"reports/test_metrics_by_age_group.csv").round(4))
display(pd.read_csv(root/"reports/test_metrics_by_status.csv").round(4))
display(pd.read_csv(root/"reports/test_metrics_by_tariff_plan.csv").round(4))
display(pd.DataFrame([{"variant":"Primary (without status)","cv_ap":metrics["mean_cv_average_precision"],"test_ap":metrics["test_score_metrics"]["average_precision"]},
 {"variant":"Sensitivity (with status)","cv_ap":status_report["with_status_cv_mean_ap"],"test_ap":status_report["with_status_test"]["average_precision"]}]).round(4))
print("Active-only test records:",status_report["active_only_rows"],"with",status_report["active_only_churners"],"churners; AP =",round(status_report["without_status_test_active_only"]["average_precision"],3))
chart("11_age_group_diagnostics.png")"""),
md("""## 11. Persist and reuse the model
The joblib artifact contains fitted preprocessing and Random Forest classifier. Metadata describes schema, threshold, matching library versions and digest. Joblib is executable object serialization: load only trusted files. The CLI validates raw inputs, makes the same two derived fields, scores and applies the saved threshold. The example is ten real test records with churn labels removed, not invented customers. Scores are historical model outputs, not calibrated personal probabilities."""),
code("""example=pd.read_csv(root/"data/processed/prediction_input_example.csv")
model,meta=load_trusted_model()
scored=predict_rows(example,model,meta)
scored.to_csv(root/"reports/prediction_output_example.csv",index=False,float_format="%.12f")
display(scored.merge(pred[[ID,"actual_churn"]],on=ID).round(4))
stored=pred.set_index(ID).loc[scored[ID]]
np.testing.assert_allclose(scored.churn_score.to_numpy(),stored.score.to_numpy(),atol=1e-10)
assert np.array_equal(scored.predicted_churn.to_numpy(),stored.predicted_churn.to_numpy())
print("Saved model and original held-out scores agree.")"""),
md("""## 12. Executive summary and verification
The dashboard highlights holdout performance, confusion matrix and the precision/recall trade-off. The threshold is illustrative and chosen without test labels; compare operational consequences rather than claiming a retention effect."""),
code("""d=metrics["test_decisions"]["selected_tuned"]
display(Markdown(f'''
- Selected model: **{metrics['selected_model']}**
- **{len(train):,} development records**, **{len(test):,} grouped holdout records**.
- Test AP **{metrics['test_score_metrics']['average_precision']:.3f}**, ROC-AUC **{metrics['test_score_metrics']['roc_auc']:.3f}**.
- At threshold **{t:.2f}**, precision **{d['precision']:.1%}**, recall **{d['recall']:.1%}**, accuracy **{d['accuracy']:.1%}**.
- **{d['tp']}** of **{metrics['test_churners']}** actual churners identified; {d['fp']} false positives and {d['fn']} missed churners.
'''))
display(Image(filename=str(root/"reports/customer_churn_prediction_overview.png"),width=1100))
assert len(clean)==len(train)+len(test)==3150
assert clean[TARGET].sum()==495
assert set(train[GROUP]).isdisjoint(test[GROUP])
assert pred.outcome.value_counts().to_dict()=={"TN":d["tn"],"TP":d["tp"],"FP":d["fp"],"FN":d["fn"]}
assert len(pred)==629 and pred[ID].is_unique
assert sweep.selected.sum()==1 and comparison.selected.sum()==1
print("Notebook reconciliation checks: PASS")"""),
md("""## 13. Limitations and extensions
- Source is one telecom company in an unspecified historic period, features summarized over nine months. No dates, customer IDs, contact consent, retention treatment, economics or future deployment labels. Group holdout controls exact repeated profiles, not hidden same-customer/temporal dependence.
- Retained repeated rows may include duplicates or genuinely identical customers; conflicting feature/label profiles cannot be resolved. Grouping reduces one source of optimism but no temporal or external validation is possible.
- Status and opaque customer value excluded; direct age omitted, but proxy effects remain. Age subgroup counts are small or have no test events; fairness is not established.
- The primary model covers all source customers including already non-active records. A true outreach program for active accounts needs an appropriate active cohort plus new validation.
- AP/ROC-AUC measure discrimination, not individual probability calibration or causal treatment response. Threshold prioritizes illustrative recall at a development precision constraint, not costs or optimal profit.
- A real customer-retention project needs current time-stamped data, consent/privacy safeguards, temporal or external evaluation, score calibration, fairness review and controlled campaign measurement.

See README, data dictionary, methodology, reports, source code, and tests for full reproduction.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","file_extension":".py","mimetype":"text/x-python"}})

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Customer_Churn_Prediction.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Customer_Churn_Prediction"}})
        (ROOT/"reports/Customer_Churn_Prediction.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
