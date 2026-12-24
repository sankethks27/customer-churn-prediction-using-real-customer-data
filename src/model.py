"""Grouped validation, threshold selection and one-time held-out evaluation."""
import json,math
import numpy as np
import pandas as pd
import joblib,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (average_precision_score,roc_auc_score,brier_score_loss,log_loss,accuracy_score,
 balanced_accuracy_score,precision_score,recall_score,f1_score,fbeta_score,confusion_matrix,classification_report,
 precision_recall_curve,roc_curve)
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from .prepare import ROOT,REPORTS,MODELS,DATA,INPUTS,FEATURES,TARGET,ID,GROUP,SEED,make_features,prepare,sha

CANDIDATES=[
 ("Prior baseline","dummy",{}),
 ("Logistic regression","logistic",{"C":1}),
 ("Balanced logistic regression","logistic",{"C":1,"class_weight":"balanced"}),
 ("Decision tree depth=5","tree",{"max_depth":5,"min_samples_leaf":10}),
 ("K-nearest neighbors","knn",{"n_neighbors":15,"weights":"distance"}),
 ("Random forest leaf=1","rf",{"min_samples_leaf":1,"max_features":"sqrt"}),
 ("Balanced random forest leaf=3","rf",{"min_samples_leaf":3,"max_features":"sqrt","class_weight":"balanced_subsample"}),
 ("Gradient boosting depth=2","gb",{"max_depth":2,"n_estimators":160,"learning_rate":.05}),
 ("Gradient boosting depth=3","gb",{"max_depth":3,"n_estimators":160,"learning_rate":.05}),
]
THRESHOLDS=np.round(np.arange(.05,.951,.01),2)
MIN_PRECISION=.50
LOG_COLUMNS=["call_failures","seconds_of_use","frequency_of_use","frequency_of_sms","distinct_called_numbers","average_seconds_per_call"]

def build_model(kind,kw,include_status=False):
    other=[c for c in FEATURES+(["status"] if include_status else []) if c not in LOG_COLUMNS]
    pre=ColumnTransformer([
      ("log_numeric",Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),
         ("log1p",FunctionTransformer(np.log1p,validate=True)),("scale",StandardScaler())]),LOG_COLUMNS),
      ("other",Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),("scale",StandardScaler())]),other)
    ],remainder="drop")
    if kind=="dummy":clf=DummyClassifier(strategy="prior")
    elif kind=="logistic":clf=LogisticRegression(**kw,max_iter=2000,random_state=SEED)
    elif kind=="tree":clf=DecisionTreeClassifier(**kw,random_state=SEED)
    elif kind=="knn":clf=KNeighborsClassifier(**kw,n_jobs=1)
    elif kind=="rf":clf=RandomForestClassifier(**kw,n_estimators=220,random_state=SEED,n_jobs=1)
    elif kind=="gb":clf=GradientBoostingClassifier(**kw,random_state=SEED)
    else:raise ValueError(kind)
    return Pipeline([("preprocess",pre),("classifier",clf)])

def score_metrics(y,s):
    y=np.asarray(y);s=np.asarray(s)
    return {"average_precision":float(average_precision_score(y,s)),"roc_auc":float(roc_auc_score(y,s)),
      "brier_score":float(brier_score_loss(y,s)),"log_loss":float(log_loss(y,s,labels=[0,1]))}
def decision_metrics(y,s,t):
    y=np.asarray(y);p=(np.asarray(s)>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {"threshold":float(t),"accuracy":float(accuracy_score(y,p)),"balanced_accuracy":float(balanced_accuracy_score(y,p)),
      "precision":float(precision_score(y,p,zero_division=0)),"recall":float(recall_score(y,p,zero_division=0)),
      "f1":float(f1_score(y,p,zero_division=0)),"f2":float(fbeta_score(y,p,beta=2,zero_division=0)),
      "specificity":float(tn/(tn+fp)) if tn+fp else None,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
      "flagged":int(p.sum()),"flagged_share":float(p.mean())}

def cv_candidate(train,kind,kw,name,include_status=False):
    X=make_features(train,include_status);y=train[TARGET]
    rows=[];preds=[]
    for fold in range(5):
        a=train.cv_fold.ne(fold);b=train.cv_fold.eq(fold)
        assert set(train.loc[a,GROUP]).isdisjoint(train.loc[b,GROUP])
        model=build_model(kind,kw,include_status).fit(X.loc[a],y.loc[a])
        p=model.predict_proba(X.loc[b])[:,1]
        rows.append({"model":name,"kind":kind,"fold":fold,"training_rows":int(a.sum()),"validation_rows":int(b.sum()),
            "validation_churn":int(y.loc[b].sum()),**score_metrics(y.loc[b],p)})
        preds.extend({"model":name,"fold":fold,ID:int(i),GROUP:int(g),"actual_churn":int(label),"score":float(score)}
            for i,g,label,score in zip(train.loc[b,ID],train.loc[b,GROUP],y.loc[b],p))
    return rows,preds

def threshold_search(y,s):
    rows=[]
    for t in THRESHOLDS:
        met=decision_metrics(y,s,t)
        rows.append({**met,"eligible_precision_constraint":bool(met["flagged"]>0 and met["precision"]>=MIN_PRECISION)})
    table=pd.DataFrame(rows)
    eligible=table[table.eligible_precision_constraint]
    constraint_met=not eligible.empty
    if not constraint_met: eligible=table
    chosen=eligible.sort_values(["f2","recall","precision","threshold"],ascending=[False,False,False,False]).iloc[0]
    t=float(chosen.threshold)
    table["selected"]=table.threshold.eq(t)
    return table,t,constraint_met

def subgroup_table(pred,col):
    rows=[]
    for group,a in pred.groupby(col,dropna=False):
        y=a.actual_churn.to_numpy();p=a.predicted_churn.to_numpy()
        tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
        rows.append({"group":int(group),"customers":len(a),"actual_churners":int(y.sum()),"observed_churn_rate":float(y.mean()),
         "flagged":int(p.sum()),"flagged_rate":float(p.mean()),"tp":int(tp),"fp":int(fp),"tn":int(tn),"fn":int(fn),
         "precision":float(tp/(tp+fp)) if tp+fp else None,"recall":float(tp/(tp+fn)) if tp+fn else None,
         "false_positive_rate":float(fp/(fp+tn)) if fp+tn else None,"mean_score":float(a.score.mean())})
    return pd.DataFrame(rows)

def fit_and_save(train,test):
    rows=[];oof=[]
    with threadpool_limits(limits=1):
        for name,kind,kw in CANDIDATES:
            print("Cross-validation:",name,flush=True)
            r,p=cv_candidate(train,kind,kw,name);rows.extend(r);oof.extend(p)
        folds=pd.DataFrame(rows);cv=pd.DataFrame(oof)
        comp=folds.groupby(["model","kind"],sort=False).agg(mean_cv_ap=("average_precision","mean"),sd_cv_ap=("average_precision","std"),
           mean_cv_roc_auc=("roc_auc","mean"),mean_cv_brier=("brier_score","mean"),mean_cv_log_loss=("log_loss","mean")).reset_index()
        comp=comp.sort_values(["mean_cv_ap","model"],ascending=[False,True]).reset_index(drop=True);comp["selected"]=comp.index==0
        name=str(comp.iloc[0].model);_,kind,kw=next(c for c in CANDIDATES if c[0]==name)
        best_oof=cv[cv.model.eq(name)].sort_values(ID)
        sweep,t,eligible=threshold_search(best_oof.actual_churn,best_oof.score)
        oof_thr=decision_metrics(best_oof.actual_churn,best_oof.score,t)
        X=make_features(train);Xt=make_features(test);y=train[TARGET];yt=test[TARGET]
        model=build_model(kind,kw).fit(X,y)
        score=model.predict_proba(Xt)[:,1]
        base=build_model("dummy",{}).fit(X,y);baseline=base.predict_proba(Xt)[:,1]
        importance=permutation_importance(model,Xt,yt,scoring="average_precision",n_repeats=5,random_state=SEED,n_jobs=1)
        # Same algorithm with early account status included, fixed group split. Sensitivity only.
        sr,sp=cv_candidate(train,kind,kw,"Selected algorithm + status",True)
        sensitivity=build_model(kind,kw,True).fit(make_features(train,True),y)
        status_score=sensitivity.predict_proba(make_features(test,True))[:,1]
    folds.to_csv(REPORTS/"cv_fold_metrics.csv",index=False,float_format="%.9f")
    cv.to_csv(REPORTS/"cv_predictions.csv",index=False,float_format="%.9f")
    comp.to_csv(REPORTS/"model_comparison.csv",index=False,float_format="%.9f")
    sweep.to_csv(REPORTS/"oof_threshold_search.csv",index=False,float_format="%.9f")
    pd.DataFrame(sr).to_csv(REPORTS/"status_sensitivity_cv.csv",index=False,float_format="%.9f")
    pred=pd.DataFrame({ID:test[ID],GROUP:test[GROUP],"age_group":test.age_group,"status":test.status,"tariff_plan":test.tariff_plan,
        "actual_churn":yt,"score":score,"predicted_churn":(score>=t).astype(int),
        "predicted_at_0_5":(score>=.5).astype(int),"prior_baseline_score":baseline,"status_sensitivity_score":status_score})
    pred["outcome"]=np.select([(pred.actual_churn==1)&(pred.predicted_churn==1),(pred.actual_churn==0)&(pred.predicted_churn==1),
         (pred.actual_churn==1)&(pred.predicted_churn==0)],["TP","FP","FN"],default="TN")
    pred.to_csv(REPORTS/"test_predictions.csv",index=False,float_format="%.12f")
    pred.sort_values(["score",ID],ascending=[False,True]).head(50).to_csv(REPORTS/"top_50_holdout_scores.csv",index=False,float_format="%.12f")
    evals={"selected_tuned":decision_metrics(yt,score,t),"selected_default_0_5":decision_metrics(yt,score,.5),
           "majority_baseline":decision_metrics(yt,baseline,.5)}
    pd.DataFrame([{"decision":name,**met} for name,met in evals.items()]).to_csv(REPORTS/"test_decision_comparison.csv",index=False,float_format="%.9f")
    pd.DataFrame(classification_report(yt,(score>=t).astype(int),labels=[0,1],target_names=["Non-churn","Churn"],output_dict=True,zero_division=0)).T.to_csv(REPORTS/"classification_report.csv")
    for c in ["age_group","status","tariff_plan"]:subgroup_table(pred,c).to_csv(REPORTS/f"test_metrics_by_{c}.csv",index=False,float_format="%.9f")
    pr,re,prth=precision_recall_curve(yt,score);fpr,tpr,roct=roc_curve(yt,score)
    pd.DataFrame({"precision":pr,"recall":re,"threshold":np.append(prth,np.nan)}).to_csv(REPORTS/"test_pr_curve.csv",index=False)
    pd.DataFrame({"fpr":fpr,"tpr":tpr,"threshold":roct}).to_csv(REPORTS/"test_roc_curve.csv",index=False)
    pred["score_bin"]=pd.cut(pred.score,np.linspace(0,1,11),include_lowest=True)
    calibration=pred.groupby("score_bin",observed=True).agg(customers=("score","size"),mean_score=("score","mean"),observed_churn_rate=("actual_churn","mean")).reset_index()
    calibration.to_csv(REPORTS/"test_calibration_bins.csv",index=False)
    rank=pred.sort_values(["score",ID],ascending=[False,True]);top=[]
    for f in [.05,.10,.20,.30]:
        n=math.ceil(len(rank)*f);a=rank.head(n)
        top.append({"target_share":f,"customers":n,"actual_churners":int(a.actual_churn.sum()),"precision_at_k":float(a.actual_churn.mean()),
            "recall_at_k":float(a.actual_churn.sum()/yt.sum()),"lift":float(a.actual_churn.mean()/yt.mean())})
    pd.DataFrame(top).to_csv(REPORTS/"fixed_capacity_ranking.csv",index=False)
    imp=pd.DataFrame({"feature":FEATURES,"ap_decrease":importance.importances_mean,"std":importance.importances_std}).sort_values("ap_decrease",ascending=False)
    imp.to_csv(REPORTS/"permutation_importance.csv",index=False,float_format="%.9f")
    active=pred[pred.status.eq(1)]
    status_report={"same_algorithm":name,"with_status_cv_mean_ap":float(pd.DataFrame(sr).average_precision.mean()),
       "without_status_cv_mean_ap":float(comp.iloc[0].mean_cv_ap),"with_status_test":score_metrics(yt,status_score),
       "without_status_test_active_only":score_metrics(active.actual_churn,active.score),"active_only_rows":len(active),
       "active_only_churners":int(active.actual_churn.sum()),
       "interpretation":"Publisher says status is first-nine-month feature; nevertheless it denotes already inactive customers and can proxy existing disengagement. Same algorithm with status evaluated for sensitivity only, not chosen/deployed. Primary still predicts all records; active-only metrics are a subgroup diagnostic, not a new model."}
    (REPORTS/"status_sensitivity.json").write_text(json.dumps(status_report,indent=2)+"\n",encoding="utf-8")
    metrics={"selected_model":name,"kind":kind,"parameters":kw,"selection_rule":"Maximum mean 5-fold grouped validation average precision; no test selection.",
       "mean_cv_average_precision":float(comp.iloc[0].mean_cv_ap),"oof_average_precision":float(average_precision_score(best_oof.actual_churn,best_oof.score)),
       "selected_threshold":t,"threshold_rule":"Maximize development pooled OOF F2 among 0.05–0.95 by 0.01 with precision >= 0.50 and at least one flag; tie-break recall, precision, higher threshold. If none eligible, maximize F2 without constraint.",
       "oof_precision_constraint_met":eligible,"oof_selected_decision":oof_thr,
       "development_rows":len(train),"test_rows":len(test),"test_churners":int(yt.sum()),"test_prevalence":float(yt.mean()),
       "test_score_metrics":score_metrics(yt,score),"baseline_test_score_metrics":score_metrics(yt,baseline),
       "test_decisions":evals,"scope":"Historical telecom data, randomized group holdout in one cohort, not time-series or future deployment evaluation. Raw predict_proba scores are not calibrated individual probabilities. Threshold is an illustrative choice, not validated intervention economics."}
    (REPORTS/"model_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    path=MODELS/"churn_classifier_pipeline.joblib";joblib.dump(model,path,compress=3)
    meta={"model":name,"model_sha256":sha(path),"sklearn_version":sklearn.__version__,"numpy_version":np.__version__,
      "raw_input_columns":INPUTS,"engineered_features":FEATURES,"threshold":t,"positive_class":1,
      "score_interpretation":"Raw model predict_proba score, not guarantee or calibrated personal probability. The binary flag applies development OOF threshold.",
      "scope":"Nine-month aggregates; historical Iranian telecom cohort with a three-month planning gap. Not current generalizable risk or approved automated decision tool.",
      "warning":"Joblib is executable Python serialization. Only load trusted artifacts in the matching environment. Digest detects corruption, not authenticity by itself."}
    (MODELS/"model_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(comp.to_string(index=False),flush=True);print(json.dumps(metrics,indent=2),flush=True);print(json.dumps(status_report,indent=2),flush=True)
    return comp,folds,sweep,pred,imp,metrics,status_report
def main():
    _,_,train,test,_=prepare();fit_and_save(train,test)
if __name__=="__main__":main()
