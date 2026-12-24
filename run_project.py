"""Reproduce the project end to end from the untouched source archive."""
import pandas as pd
from src.prepare import prepare,DATA,REPORTS
from src.model import fit_and_save
from src.predict import predict_rows,load_trusted_model
from src.visualize import main as plot

def main():
    _,_,train,test,quality=prepare()
    print(f"{quality['raw_rows']} raw rows; {len(train)} development; {len(test)} holdout.")
    fit_and_save(train,test)
    model,meta=load_trusted_model()
    predict_rows(pd.read_csv(DATA/"prediction_input_example.csv"),model,meta).to_csv(REPORTS/"prediction_output_example.csv",index=False,float_format="%.12f")
    plot()
    print("All analysis and scoring artifacts regenerated.")
if __name__=="__main__":main()
