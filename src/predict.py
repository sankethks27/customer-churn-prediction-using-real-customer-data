"""Score compatible, historical nine-month telecom usage records from CSV."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn,joblib
from .prepare import ROOT,MODELS,DATA,REPORTS,INPUTS,ID,make_features,sha

def validate_input(frame):
    absent=[c for c in INPUTS if c not in frame]
    if absent:raise ValueError("Missing raw inputs: "+", ".join(absent))
    for c in INPUTS:
        n=pd.to_numeric(frame[c],errors="coerce")
        if not (n.notna()&np.isfinite(n)&n.ge(0)&n.mod(1).eq(0)).all():raise ValueError(f"{c} must have finite nonnegative whole numbers.")
    for c,allowed in [("complains",[0,1]),("tariff_plan",[1,2]),("charge_amount",list(range(11)))]:
        if not pd.to_numeric(frame[c]).isin(allowed).all():raise ValueError(f"Invalid source code(s) in {c}.")
    if not pd.to_numeric(frame.subscription_length).gt(0).all():raise ValueError("subscription_length must be positive.")
    if ID in frame and (frame[ID].isna().any() or not frame[ID].is_unique):raise ValueError("Optional row_id must be unique and nonmissing.")
def load_trusted_model():
    meta=json.loads((MODELS/"model_metadata.json").read_text())
    path=MODELS/"churn_classifier_pipeline.joblib"
    if sha(path)!=meta["model_sha256"]:raise ValueError("Model digest differs from manifest.")
    if sklearn.__version__!=meta["sklearn_version"]:raise ValueError(f"Use scikit-learn {meta['sklearn_version']}.")
    if meta["raw_input_columns"]!=INPUTS:raise ValueError("Unexpected metadata input schema.")
    return joblib.load(path),meta
def predict_rows(frame,model,meta):
    validate_input(frame)
    score=model.predict_proba(make_features(frame))[:,1]
    t=float(meta["threshold"])
    out=pd.DataFrame({"churn_score":score,"threshold":t,"predicted_churn":(score>=t).astype(int)})
    if ID in frame:out.insert(0,ID,frame[ID].to_numpy())
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=DATA/"prediction_input_example.csv")
    p.add_argument("--output",type=Path,default=REPORTS/"prediction_output_example.csv")
    args=p.parse_args();frame=pd.read_csv(args.input)
    model,meta=load_trusted_model()
    out=predict_rows(frame,model,meta)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False,float_format="%.12f")
    print(out.to_string(index=False))
if __name__=="__main__":main()
