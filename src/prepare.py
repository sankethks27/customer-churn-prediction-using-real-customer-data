"""Read the official UCI source and split identical feature profiles together."""
from pathlib import Path
from zipfile import ZipFile
import io,hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"data/original/iranian_churn_dataset.zip"
RAW=ROOT/"data/original/Customer Churn.csv"
DATA=ROOT/"data/processed";REPORTS=ROOT/"reports";MODELS=ROOT/"models"
SEED=42;CV_SEED=17
TARGET="churn";ID="row_id";GROUP="profile_group"
MAP={"Call  Failure":"call_failures","Complains":"complains","Subscription  Length":"subscription_length",
 "Charge  Amount":"charge_amount","Seconds of Use":"seconds_of_use","Frequency of use":"frequency_of_use",
 "Frequency of SMS":"frequency_of_sms","Distinct Called Numbers":"distinct_called_numbers",
 "Age Group":"age_group","Tariff Plan":"tariff_plan","Status":"status","Age":"age",
 "Customer Value":"customer_value","Churn":"churn"}
INPUTS=["call_failures","complains","subscription_length","charge_amount","seconds_of_use",
        "frequency_of_use","frequency_of_sms","distinct_called_numbers","tariff_plan"]
DERIVED=["average_seconds_per_call","no_calls"]
FEATURES=INPUTS+DERIVED
EXCLUDED=["age_group","age","status","customer_value"]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_raw():
    with ZipFile(ARCHIVE) as z:
        return pd.read_csv(io.BytesIO(z.read("Customer Churn.csv")))
def make_features(frame,include_status=False):
    required=INPUTS+(["status"] if include_status else [])
    absent=[c for c in required if c not in frame]
    if absent:raise ValueError("Missing feature columns: "+", ".join(absent))
    r=frame[required].copy()
    for c in required:r[c]=pd.to_numeric(r[c],errors="coerce")
    denom=r.frequency_of_use
    r["average_seconds_per_call"]=np.divide(r.seconds_of_use,denom.where(denom.gt(0))).where(denom.gt(0),0)
    # A genuinely missing frequency is not recoded as zero.
    r.loc[denom.isna(),"average_seconds_per_call"]=np.nan
    r["no_calls"]=denom.eq(0).astype(float).where(denom.notna())
    return r[FEATURES+(["status"] if include_status else [])]

def prepare():
    for p in [DATA,REPORTS,MODELS]:p.mkdir(exist_ok=True,parents=True)
    raw=read_raw();assert list(raw.columns)==list(MAP)
    d=raw.rename(columns=MAP).copy()
    d.insert(0,ID,np.arange(1,len(d)+1))
    # Raw model-input vectors, not target or excluded data, define the group.
    groups=pd.factorize(pd.MultiIndex.from_frame(d[INPUTS]),sort=False)[0]
    d.insert(1,GROUP,groups)
    assert d[TARGET].isin([0,1]).all() and d[INPUTS].notna().all().all()
    split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    tr,te=next(split.split(d[INPUTS],d[TARGET],groups))
    train=d.iloc[tr].copy().reset_index(drop=True);test=d.iloc[te].copy().reset_index(drop=True)
    assert set(train[GROUP]).isdisjoint(test[GROUP])
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=CV_SEED)
    train["cv_fold"]=-1
    for fold,(_,valid) in enumerate(cv.split(train[INPUTS],train[TARGET],train[GROUP])):
        train.loc[valid,"cv_fold"]=fold
    assert train.cv_fold.ge(0).all() and train.groupby(GROUP).cv_fold.nunique().eq(1).all()
    test["cv_fold"]=-1
    d["split"]="development";d.loc[te,"split"]="test"
    d["cv_fold"]=-1;d.loc[tr,"cv_fold"]=train.cv_fold.to_numpy()
    d.to_csv(DATA/"cleaned_customers.csv",index=False)
    train.to_csv(DATA/"development_customers.csv",index=False)
    test.to_csv(DATA/"test_customers.csv",index=False)
    test[[ID,*INPUTS]].sort_values(ID).head(10).to_csv(DATA/"prediction_input_example.csv",index=False)
    make_features(train).assign(row_id=train[ID],profile_group=train[GROUP],churn=train[TARGET],cv_fold=train.cv_fold).to_csv(DATA/"development_features.csv",index=False)
    make_features(test).assign(row_id=test[ID],profile_group=test[GROUP],churn=test[TARGET]).to_csv(DATA/"test_features.csv",index=False)
    pd.DataFrame({"source_column":raw.columns,"missing_count":raw.isna().sum().to_numpy(),"missing_pct":100*raw.isna().mean().to_numpy()}).to_csv(REPORTS/"raw_missingness.csv",index=False)
    dev_summary=train.groupby(TARGET)[INPUTS].agg(["count","median","mean"])
    dev_summary.columns=["__".join(x) for x in dev_summary.columns];dev_summary.to_csv(REPORTS/"development_usage_summary.csv")
    for col in ["complains","tariff_plan","status","age_group","charge_amount"]:
        g=train.groupby(col)[TARGET].agg(customers="size",churners="sum").reset_index()
        g["observed_churn_rate"]=g.churners/g.customers;g.to_csv(REPORTS/f"development_churn_by_{col}.csv",index=False)
    split_report=[]
    for name,a in [("development",train),("test",test)]:
        split_report.append({"split":name,"rows":len(a),"non_churn":int((a[TARGET]==0).sum()),"churn":int(a[TARGET].sum()),
            "churn_rate":float(a[TARGET].mean()),"unique_profiles":a[GROUP].nunique()})
    pd.DataFrame(split_report).to_csv(REPORTS/"split_summary.csv",index=False)
    cv_counts=train.groupby("cv_fold")[TARGET].agg(validation_rows="size",churners="sum").reset_index()
    cv_counts["training_rows"]=len(train)-cv_counts.validation_rows
    cv_counts.to_csv(REPORTS/"cv_split_summary.csv",index=False)
    group_counts=d.groupby(GROUP)[TARGET].agg(rows="size",churners="sum",distinct_labels="nunique").reset_index()
    group_counts.to_csv(REPORTS/"profile_group_audit.csv",index=False)
    q={"raw_rows":len(raw),"raw_columns":raw.shape[1],"missing_cells":int(raw.isna().sum().sum()),"full_duplicate_rows":int(raw.duplicated().sum()),
       "duplicate_rows_ignoring_target":int(raw.drop(columns="Churn").duplicated().sum()),
       "non_churn":int((d[TARGET]==0).sum()),"churn":int(d[TARGET].sum()),"churn_rate":float(d[TARGET].mean()),
       "unique_model_input_profiles":d[GROUP].nunique(),"repeated_core_feature_rows":len(d)-d[GROUP].nunique(),
       "groups_with_conflicting_labels":int(group_counts.distinct_labels.gt(1).sum()),"largest_profile_group":int(group_counts.rows.max()),
       "development_rows":len(train),"test_rows":len(test),"development_churn":int(train[TARGET].sum()),"test_churn":int(test[TARGET].sum()),
       "profile_groups_overlapping_split":0,"raw_model_inputs":len(INPUTS),"engineered_model_features":len(FEATURES),
       "empirical_charge_amount_min":int(d.charge_amount.min()),"empirical_charge_amount_max":int(d.charge_amount.max()),
       "zero_call_frequency_rows":int(d.frequency_of_use.eq(0).sum()),"zero_call_frequency_positive_seconds":int((d.frequency_of_use.eq(0)&d.seconds_of_use.gt(0)).sum()),
       "source_archive_sha256":sha(ARCHIVE),"raw_csv_sha256":sha(RAW),
       "notes":"No customer ID or timestamps in actual CSV. All original rows retained, duplicate profiles grouped for leakage-aware splitting. Publisher describes first-nine-month attributes and month-12 outcome. Charge code 10 actually occurs although summary describes 0–9. Primary model excludes status, customer value, age and age group. Status considered only in sensitivity analysis."}
    (REPORTS/"data_quality.json").write_text(json.dumps(q,indent=2)+"\n",encoding="utf-8")
    manifest={"dataset":"Iranian Churn","citation":"Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z",
       "dataset_url":"https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset",
       "download_url":"https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip",
       "license":"CC BY 4.0","license_url":"https://creativecommons.org/licenses/by/4.0/",
       "archive_member":"Customer Churn.csv","source_archive_sha256":q["source_archive_sha256"],"raw_csv_sha256":q["raw_csv_sha256"],
       "modifications":"Exact original archive and extracted CSV unchanged. Renamed columns, added row and profile identifiers, retained all rows, created grouped split/folds, engineered two usage features and modeled outcomes. No fabricated records or IDs presented as source customer identifiers."}
    (ROOT/"data/source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return raw,d,train,test,q
def main():
    *_,q=prepare();print(json.dumps(q,indent=2))
if __name__=="__main__":main()
