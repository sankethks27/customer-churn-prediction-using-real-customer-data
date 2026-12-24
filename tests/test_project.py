"""Verify original data, duplicate-safe splits, selection, scoring and notebook."""
import hashlib,json,unittest
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,confusion_matrix
from src.prepare import ROOT,ARCHIVE,RAW,DATA,REPORTS,INPUTS,FEATURES,ID,GROUP,TARGET,MAP,read_raw,make_features
from src.predict import load_trusted_model,predict_rows

class TestChurnProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=read_raw()
        cls.d=pd.read_csv(DATA/"cleaned_customers.csv")
        cls.train=pd.read_csv(DATA/"development_customers.csv")
        cls.test=pd.read_csv(DATA/"test_customers.csv")
        cls.pred=pd.read_csv(REPORTS/"test_predictions.csv")
        cls.metrics=json.loads((REPORTS/"model_metrics.json").read_text())
        cls.q=json.loads((REPORTS/"data_quality.json").read_text())
        cls.example=pd.read_csv(DATA/"prediction_input_example.csv")

    def test_01_original_source(self):
        self.assertEqual(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),"696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66")
        self.assertEqual(hashlib.sha256(RAW.read_bytes()).hexdigest(),"90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1")
        with ZipFile(ARCHIVE) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.read("Customer Churn.csv"),RAW.read_bytes())
        self.assertEqual(self.raw.shape,(3150,14))
        self.assertEqual(self.raw.isna().sum().sum(),0)
        self.assertEqual(self.raw.Churn.value_counts().to_dict(),{0:2655,1:495})
        self.assertEqual(int(self.raw.duplicated().sum()),300)
        self.assertEqual(self.raw["Charge  Amount"].max(),10)
        self.assertEqual(list(self.raw.columns),list(MAP))

    def test_02_all_rows_preserved_and_grouped(self):
        self.assertEqual(len(self.d),3150)
        self.assertEqual(self.d[ID].tolist(),list(range(1,3151)))
        pd.testing.assert_frame_equal(self.d[list(MAP.values())],self.raw.rename(columns=MAP),check_dtype=False)
        self.assertEqual(self.d[GROUP].nunique(),2785)
        self.assertEqual(self.d.groupby(GROUP)[TARGET].nunique().gt(1).sum(),18)
        self.assertTrue(self.d.groupby(INPUTS)[GROUP].nunique().eq(1).all())
        self.assertTrue(self.d.groupby(GROUP)[INPUTS].nunique().eq(1).all().all())

    def test_03_group_safe_split_and_folds(self):
        self.assertEqual(len(self.train),2521)
        self.assertEqual(len(self.test),629)
        self.assertEqual(self.train[TARGET].sum(),397)
        self.assertEqual(self.test[TARGET].sum(),98)
        self.assertTrue(set(self.train[GROUP]).isdisjoint(self.test[GROUP]))
        self.assertTrue(set(self.train[ID]).isdisjoint(self.test[ID]))
        self.assertEqual(set(self.train.cv_fold),set(range(5)))
        self.assertTrue(self.train.groupby(GROUP).cv_fold.nunique().eq(1).all())
        for f in range(5):
            a=self.train[self.train.cv_fold.ne(f)]
            b=self.train[self.train.cv_fold.eq(f)]
            self.assertTrue(set(a[GROUP]).isdisjoint(b[GROUP]))

    def test_04_features_exclude_opaque_and_demographic_columns(self):
        X=make_features(self.d)
        self.assertEqual(X.columns.tolist(),FEATURES)
        self.assertEqual(len(FEATURES),11)
        self.assertTrue(set(["age","age_group","status","customer_value",ID,GROUP,TARGET]).isdisjoint(X.columns))
        zero=self.d.frequency_of_use.eq(0)
        self.assertEqual(int(zero.sum()),154)
        self.assertTrue(X.loc[zero,"average_seconds_per_call"].eq(0).all())
        self.assertTrue(X.loc[zero,"no_calls"].eq(1).all())
        np.testing.assert_allclose(X.loc[~zero,"average_seconds_per_call"],self.d.loc[~zero,"seconds_of_use"]/self.d.loc[~zero,"frequency_of_use"])

    def test_05_validation_model_selection(self):
        f=pd.read_csv(REPORTS/"cv_fold_metrics.csv")
        c=pd.read_csv(REPORTS/"model_comparison.csv")
        p=pd.read_csv(REPORTS/"cv_predictions.csv")
        self.assertEqual(len(f),45)
        self.assertEqual(len(c),9)
        self.assertEqual(len(p),9*2521)
        self.assertTrue(set(p[ID]).isdisjoint(self.test[ID]))
        self.assertTrue(p.groupby(["model",ID]).size().eq(1).all())
        self.assertEqual(c.selected.sum(),1)
        self.assertEqual(c.loc[c.mean_cv_ap.idxmax(),"model"],self.metrics["selected_model"])
        self.assertEqual(self.metrics["selected_model"],"Random forest leaf=1")
        self.assertAlmostEqual(self.metrics["mean_cv_average_precision"],0.886144731,places=5)

    def test_06_oof_threshold_rule(self):
        s=pd.read_csv(REPORTS/"oof_threshold_search.csv")
        e=s[s.eligible_precision_constraint].sort_values(["f2","recall","precision","threshold"],ascending=False)
        self.assertEqual(s.selected.sum(),1)
        self.assertTrue(self.metrics["oof_precision_constraint_met"])
        self.assertAlmostEqual(e.iloc[0].threshold,self.metrics["selected_threshold"])
        self.assertEqual(self.metrics["selected_threshold"],0.17)
        self.assertGreaterEqual(e.iloc[0].precision,.50)
        self.assertEqual(len(s),91)

    def test_07_holdout_metrics(self):
        p=self.pred
        self.assertEqual(len(p),629)
        self.assertEqual(set(p[ID]),set(self.test[ID]))
        m=self.metrics["test_score_metrics"]
        # Score export rounding may collapse mathematically equal vote fractions; values match original ranking.
        self.assertAlmostEqual(average_precision_score(p.actual_churn,p.score),m["average_precision"],places=5)
        self.assertAlmostEqual(roc_auc_score(p.actual_churn,p.score),m["roc_auc"],places=5)
        self.assertAlmostEqual(brier_score_loss(p.actual_churn,p.score),m["brier_score"],places=7)
        d=self.metrics["test_decisions"]["selected_tuned"]
        self.assertEqual(confusion_matrix(p.actual_churn,p.predicted_churn,labels=[0,1]).tolist(),[[494,37],[6,92]])
        self.assertEqual(d["tp"]+d["fp"],d["flagged"])
        self.assertEqual(d["tp"]+d["fn"],98)
        base=self.metrics["test_decisions"]["majority_baseline"]
        self.assertEqual(base["recall"],0)
        self.assertAlmostEqual(base["accuracy"],531/629)

    def test_08_pipeline_reproduces_all_test_scores(self):
        model,meta=load_trusted_model()
        self.assertEqual(meta["raw_input_columns"],INPUTS)
        self.assertEqual(meta["engineered_features"],FEATURES)
        self.assertEqual(float(meta["threshold"]),.17)
        actual=predict_rows(self.test[[ID,*INPUTS]],model,meta)
        expected=self.pred.set_index(ID).loc[actual[ID]]
        np.testing.assert_allclose(actual.churn_score,expected.score,atol=1e-11,rtol=0)
        self.assertTrue(np.array_equal(actual.predicted_churn,expected.predicted_churn))
        self.assertEqual(model.named_steps["classifier"].n_estimators,220)

    def test_09_real_example_and_bad_input(self):
        model,meta=load_trusted_model()
        self.assertNotIn(TARGET,self.example)
        self.assertEqual(len(self.example),10)
        self.assertTrue(set(self.example[ID]).issubset(self.test[ID]))
        s=predict_rows(self.example,model,meta)
        stored=pd.read_csv(REPORTS/"prediction_output_example.csv")
        np.testing.assert_allclose(s.churn_score,stored.churn_score,atol=1e-11)
        self.assertTrue(np.array_equal(s.predicted_churn,stored.predicted_churn))
        a=self.example.copy();a.loc[0,"charge_amount"]=99
        with self.assertRaises(ValueError):predict_rows(a,model,meta)
        a=self.example.copy();a.loc[0,"frequency_of_use"]=-1
        with self.assertRaises(ValueError):predict_rows(a,model,meta)
        a=self.example.copy();a.loc[0,"complains"]=7
        with self.assertRaises(ValueError):predict_rows(a,model,meta)
        with self.assertRaises(ValueError):predict_rows(self.example.drop(columns=["complains"]),model,meta)

    def test_10_diagnostics_reconcile(self):
        for name in ["age_group","tariff_plan","status"]:
            t=pd.read_csv(REPORTS/f"test_metrics_by_{name}.csv")
            self.assertEqual(t.customers.sum(),629)
            self.assertEqual(t.actual_churners.sum(),98)
            self.assertEqual(t.tp.sum(),92)
        age=pd.read_csv(REPORTS/"test_metrics_by_age_group.csv")
        self.assertTrue(age.loc[age.actual_churners.eq(0),"recall"].isna().all())
        imp=pd.read_csv(REPORTS/"permutation_importance.csv")
        self.assertEqual(set(imp.feature),set(FEATURES))
        cal=pd.read_csv(REPORTS/"test_calibration_bins.csv")
        self.assertEqual(cal.customers.sum(),629)
        cap=pd.read_csv(REPORTS/"fixed_capacity_ranking.csv")
        self.assertEqual(cap.customers.tolist(),[32,63,126,189])
        self.assertEqual(cap.actual_churners.tolist(),[32,58,91,98])
        sen=json.loads((REPORTS/"status_sensitivity.json").read_text())
        self.assertEqual(sen["active_only_rows"],475)
        self.assertEqual(sen["active_only_churners"],20)
        self.assertEqual(len(list((REPORTS/"figures").glob("*.png"))),11)

    def test_11_executed_notebook(self):
        n=json.loads((ROOT/"notebooks/Customer_Churn_Prediction.ipynb").read_text())
        cells=[c for c in n["cells"] if c["cell_type"]=="code"]
        self.assertEqual(len(cells),12)
        self.assertTrue(all(c["execution_count"] and c["outputs"] for c in cells))
        outs=[o for c in cells for o in c["outputs"]]
        self.assertFalse(any(o["output_type"]=="error" for o in outs))
        self.assertEqual(sum("image/png" in o.get("data",{}) for o in outs),12)
        self.assertTrue(any("Notebook reconciliation checks: PASS" in str(o.get("text","")) for o in outs))
        self.assertGreater((REPORTS/"Customer_Churn_Prediction.html").stat().st_size,100000)
if __name__=="__main__":unittest.main()
