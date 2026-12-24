"""Build diagnostic plots and a single-page classification dashboard."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch
from .prepare import REPORTS,DATA

FIGURES=REPORTS/"figures"
INK="#173848";MUTED="#55717E";TEAL="#087F86";BLUE="#5275A4";GOLD="#C38A3F";LIGHT="#DCE8EC";BG="#F0F5F6";RED="#B65C55"
LABELS={"call_failures":"Call failures","complains":"Complaint indicator","subscription_length":"Subscription length","charge_amount":"Charge code",
"seconds_of_use":"Call seconds","frequency_of_use":"Call frequency","frequency_of_sms":"SMS frequency","distinct_called_numbers":"Distinct called numbers",
"tariff_plan":"Tariff plan","average_seconds_per_call":"Average seconds/call","no_calls":"No-calls indicator"}
def init():
    FIGURES.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,"axes.titleweight":"bold",
       "axes.labelcolor":MUTED,"axes.titlecolor":INK,"text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
       "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
       "axes.axisbelow":True,"grid.color":LIGHT,"grid.linewidth":.8,"figure.facecolor":"white"})
def heading(fig,title,sub):
    fig.text(.035,.97,title,va="top",weight="bold",fontsize=19)
    fig.text(.035,.865,sub,va="top",fontsize=10.5,color=MUTED)
def save(fig,n):
    fig.savefig(FIGURES/n,dpi=140,bbox_inches="tight",pad_inches=.23);plt.close(fig)

def balance(split):
    fig,ax=plt.subplots(figsize=(10.5,5.6));fig.subplots_adjust(left=.16,right=.95,top=.75,bottom=.15)
    heading(fig,"Churn is the minority outcome","3,150 original rows retained; identical core feature profiles grouped before splitting.")
    y=np.arange(len(split));b=ax.barh(y,split.non_churn,color=BLUE,label="Non-churn",height=.54)
    c=ax.barh(y,split.churn,left=split.non_churn,color=GOLD,label="Churn",height=.54)
    ax.set_yticks(y,["Development","Grouped holdout"]);ax.invert_yaxis()
    for i,row in split.iterrows():
        ax.text(row.non_churn/2,i,f"{row.non_churn:,}",ha="center",va="center",color="white",weight="bold")
        ax.text(row.non_churn+row.churn/2,i,f"{row.churn:,}",ha="center",va="center",color="white",weight="bold")
        ax.text(row.rows+30,i,f"{row.churn_rate:.1%} churn",va="center",fontsize=10,weight="bold")
    ax.set_xlim(0,split.rows.max()*1.23);ax.set_xlabel("Customer records");ax.grid(axis="x");ax.legend(frameon=False,loc="lower right")
    save(fig,"01_class_balance_and_split.png")
def eda_rates():
    fig,axes=plt.subplots(1,3,figsize=(13.1,5.3));fig.subplots_adjust(left=.075,right=.97,top=.74,bottom=.17,wspace=.32)
    heading(fig,"Complaint and account status have distinct observed churn rates","Development data only. Status is excluded from the primary model to avoid relying on known inactivity.")
    specs=[("complains",["No complaint","Complaint"],"Complaint recorded"),
       ("tariff_plan",["Pay-as-you-go","Contractual"],"Tariff plan"),("status",["Active","Non-active"],"Prior status (excluded)")]
    for ax,(col,labels,title) in zip(axes,specs):
        d=pd.read_csv(REPORTS/f"development_churn_by_{col}.csv")
        bars=ax.bar(labels,d.observed_churn_rate,color=[BLUE,GOLD],width=.6)
        ax.bar_label(bars,labels=[f"{v:.1%}\n(n={n:,})" for v,n in zip(d.observed_churn_rate,d.customers)],padding=4,fontsize=10)
        ax.set_ylim(0,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y");ax.set_title(title,fontsize=12)
        ax.tick_params(axis="x",labelrotation=10)
    axes[0].set_ylabel("Observed churn rate");save(fig,"02_development_churn_rates.png")
def usage(dev):
    fig,axes=plt.subplots(1,3,figsize=(13.2,5.3));fig.subplots_adjust(left=.075,right=.97,top=.74,bottom=.16,wspace=.3)
    heading(fig,"Usage differs between observed churn and non-churn groups","Development records only. Boxes show distributions on log(1+x) scale; associations are not causes.")
    for ax,col in zip(axes,["seconds_of_use","frequency_of_use","frequency_of_sms"]):
        vals=[np.log1p(dev.loc[dev.churn.eq(k),col]) for k in [0,1]]
        box=ax.boxplot(vals,tick_labels=["Non-churn","Churn"],patch_artist=True,showfliers=True,
            flierprops={"markersize":2,"alpha":.25,"markeredgecolor":MUTED},medianprops={"color":INK,"linewidth":1.5})
        for patch,colr in zip(box["boxes"],[BLUE,GOLD]):patch.set_facecolor(colr);patch.set_alpha(.7)
        ax.set_title(LABELS[col]);ax.grid(axis="y");ax.set_ylabel("log(1 + value)")
    save(fig,"03_development_usage_distributions.png")
def cv_chart(comp):
    d=comp.sort_values("mean_cv_ap")
    fig,ax=plt.subplots(figsize=(11.5,6.5));fig.subplots_adjust(left=.36,right=.96,top=.78,bottom=.12)
    heading(fig,"Random forest leads grouped validation","Mean average precision (AP) across 5 grouped folds. Error bars: ±1 fold standard deviation.")
    ax.barh(d.model,d.mean_cv_ap,xerr=d.sd_cv_ap,color=[TEAL if s else "#A5B5BC" if k=="dummy" else BLUE for s,k in zip(d.selected,d.kind)],capsize=3,height=.62)
    for i,r in enumerate(d.itertuples()):ax.text(r.mean_cv_ap+r.sd_cv_ap+.015,i,f"{r.mean_cv_ap:.3f}",va="center",fontsize=9)
    ax.set_xlim(0,1.12);ax.set_xlabel("Mean validation AP (higher is better)");ax.grid(axis="x")
    save(fig,"04_grouped_model_comparison.png")
def threshold_chart(sweep,m):
    fig,ax=plt.subplots(figsize=(11.2,5.9));fig.subplots_adjust(left=.10,right=.96,top=.76,bottom=.14)
    heading(fig,"Tune the decision threshold before seeing test outcomes","Pooled development OOF scores; maximize F2 subject to precision ≥50%. Lower threshold may flag more customers.")
    ax.plot(sweep.threshold,sweep.precision,label="Precision",color=BLUE,lw=2)
    ax.plot(sweep.threshold,sweep.recall,label="Recall",color=TEAL,lw=2)
    ax.plot(sweep.threshold,sweep.f2,label="F2",color=GOLD,lw=2.4)
    ax.axhline(.5,color=MUTED,linestyle=":",label="Minimum precision")
    t=m["selected_threshold"];ax.axvline(t,color=INK,linestyle="--",label=f"Selected threshold {t:.2f}")
    row=sweep[sweep.selected].iloc[0];ax.scatter([t]*3,[row.precision,row.recall,row.f2],s=55,c=[BLUE,TEAL,GOLD],zorder=4)
    ax.set_xlim(.05,.95);ax.set_ylim(0,1.04);ax.set_xlabel("Model score threshold");ax.set_ylabel("Development metric");ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(True);ax.legend(frameon=False,loc="lower left",ncol=2)
    save(fig,"05_oof_threshold_selection.png")
def curves(m):
    pr=pd.read_csv(REPORTS/"test_pr_curve.csv");roc=pd.read_csv(REPORTS/"test_roc_curve.csv")
    fig,axes=plt.subplots(1,2,figsize=(12.8,6));fig.subplots_adjust(left=.09,right=.97,top=.75,bottom=.14,wspace=.28)
    heading(fig,"Held-out precision–recall and ROC curves","629 grouped holdout records, 98 actual churners. AP is not trapezoidal PR-AUC.")
    ax=axes[0];ax.step(pr.recall,pr.precision,where="post",color=TEAL,lw=2,label=f"AP = {m['test_score_metrics']['average_precision']:.3f}")
    ax.axhline(m["test_prevalence"],color=GOLD,ls="--",label=f"Prior baseline = {m['test_prevalence']:.3f}")
    met=m["test_decisions"]["selected_tuned"];ax.scatter(met["recall"],met["precision"],s=60,c=RED,zorder=4,label=f"Threshold {m['selected_threshold']:.2f}")
    ax.set_xlabel("Recall");ax.set_ylabel("Precision");ax.set_title("Precision–recall")
    ax=axes[1];ax.plot(roc.fpr,roc.tpr,color=TEAL,lw=2,label=f"ROC-AUC = {m['test_score_metrics']['roc_auc']:.3f}")
    ax.plot([0,1],[0,1],"--",color=GOLD,label="No-skill diagonal")
    ax.scatter(1-met["specificity"],met["recall"],s=60,c=RED,zorder=4,label=f"Threshold {m['selected_threshold']:.2f}")
    ax.set_xlabel("False positive rate");ax.set_ylabel("True positive rate");ax.set_title("Receiver operating characteristic")
    for a in axes:a.set_xlim(0,1.02);a.set_ylim(0,1.02);a.grid(True);a.legend(frameon=False,loc="lower left" if a==axes[0] else "lower right",fontsize=9)
    save(fig,"06_test_roc_and_precision_recall.png")
def draw_conf(ax,d,compact=False):
    a=np.array([[d["tn"],d["fp"]],[d["fn"],d["tp"]]])
    ax.imshow(a,cmap="Blues",vmin=0,vmax=a.max(),aspect="equal")
    labels=[["TN","FP"],["FN","TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{a[i,j]}\n{labels[i][j]}",ha="center",va="center",fontsize=16 if compact else 19,weight="bold",color="white" if a[i,j]>a.max()*.55 else INK)
    ax.set_xticks([0,1],["Non-churn","Churn"]);ax.set_yticks([0,1],["Non-churn","Churn"]);ax.set_xlabel("Predicted");ax.set_ylabel("Actual")
    ax.tick_params(length=0)
def confusion(m):
    fig,axes=plt.subplots(1,2,figsize=(12,6.3));fig.subplots_adjust(left=.12,right=.96,top=.75,bottom=.15,wspace=.28)
    heading(fig,"Lowering the threshold recovers more actual churners","Same test rows and same model; the threshold was chosen on development folds only.")
    for ax,key,title in zip(axes,["selected_default_0_5","selected_tuned"],["Default threshold 0.50",f"Selected threshold {m['selected_threshold']:.2f}"]):
        d=m["test_decisions"][key];draw_conf(ax,d)
        ax.set_title(title+f"\nRecall {d['recall']:.1%}  |  Precision {d['precision']:.1%}",fontsize=12,pad=9)
    save(fig,"07_confusion_matrices.png")
def importance_chart(imp):
    d=imp.sort_values("ap_decrease")
    fig,ax=plt.subplots(figsize=(10.6,6.6));fig.subplots_adjust(left=.30,right=.96,top=.77,bottom=.12)
    heading(fig,"Complaint indicator contributes most to ranking","Test-set permutation importance, five repeats. AP decrease under shuffling; not causal effects.")
    ax.barh([LABELS[f] for f in d.feature],d.ap_decrease,xerr=d["std"],capsize=3,color=TEAL,height=.64)
    ax.axvline(0,color=MUTED,lw=.8);ax.set_xlabel("Decrease in average precision after shuffling");ax.grid(axis="x")
    save(fig,"08_permutation_importance.png")
def calibration(m):
    d=pd.read_csv(REPORTS/"test_calibration_bins.csv")
    fig,ax=plt.subplots(figsize=(9.8,6.6));fig.subplots_adjust(left=.12,right=.96,top=.76,bottom=.15)
    heading(fig,"Compare score bins with observed churn frequency","Equal-width score bins; marker size represents customer count. Raw scores are not calibrated individual probabilities.")
    ax.plot([0,1],[0,1],"--",color=GOLD,lw=1.6,label="Perfect reliability")
    ax.plot(d.mean_score,d.observed_churn_rate,color=TEAL,alpha=.7,lw=1.5)
    ax.scatter(d.mean_score,d.observed_churn_rate,s=20+5*np.sqrt(d.customers),color=TEAL,alpha=.70,edgecolors="white",lw=1,label="Observed bins",clip_on=False)
    ax.set_xlim(0,1.03);ax.set_ylim(0,1.03);ax.set_xlabel("Mean model score");ax.set_ylabel("Observed churn rate");ax.grid(True);ax.legend(frameon=False,loc="upper left")
    ax.text(.98,.02,f"Brier = {m['test_score_metrics']['brier_score']:.3f}",transform=ax.transAxes,va="bottom",ha="right",fontsize=12,weight="bold")
    save(fig,"09_score_reliability.png")
def capacity():
    d=pd.read_csv(REPORTS/"fixed_capacity_ranking.csv")
    fig,ax=plt.subplots(figsize=(10.7,5.8));fig.subplots_adjust(left=.09,right=.96,top=.75,bottom=.14)
    heading(fig,"Ranking helps prioritize a limited contact capacity","Fixed top-score fractions chosen for illustration, not outcome-based tuning. No retention effect is established.")
    x=np.arange(len(d));a=ax.bar(x-.18,d.precision_at_k,width=.33,color=BLUE,label="Precision in targeted records")
    b=ax.bar(x+.18,d.recall_at_k,width=.33,color=TEAL,label="Share of actual churners captured")
    ax.bar_label(a,labels=[f"{v:.0%}" for v in d.precision_at_k],padding=3,fontsize=10)
    ax.bar_label(b,labels=[f"{v:.0%}" for v in d.recall_at_k],padding=3,fontsize=10)
    ax.set_xticks(x,[f"Top {s:.0%}\n(n={n})" for s,n in zip(d.target_share,d.customers)])
    ax.legend(frameon=False,loc="upper center",ncol=2);ax.set_ylim(0,1.29);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y");ax.set_xlabel("Hypothetical ranking-based capacity")
    save(fig,"10_fixed_capacity_ranking.png")
def subgroup():
    d=pd.read_csv(REPORTS/"test_metrics_by_age_group.csv")
    fig,ax=plt.subplots(figsize=(11,5.8));fig.subplots_adjust(left=.10,right=.96,top=.75,bottom=.16)
    heading(fig,"Inspect age-group errors cautiously","Age is excluded from the model. Groups 1 and 5 have zero observed test churners, so recall is undefined.")
    x=np.arange(len(d));a=ax.bar(x-.18,d.observed_churn_rate,width=.32,color=BLUE,label="Observed churn rate")
    b=ax.bar(x+.18,d.flagged_rate,width=.32,color=GOLD,label="Flagged rate")
    ax.set_xticks(x,[f"Group {g}\n(n={n}, events={e})" for g,n,e in zip(d.group,d.customers,d.actual_churners)])
    ax.set_ylim(0,max(d.flagged_rate.max(),d.observed_churn_rate.max())*1.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y");ax.legend(frameon=False,loc="upper right")
    ax.set_ylabel("Share of group");save(fig,"11_age_group_diagnostics.png")
def dashboard(m):
    fig=plt.figure(figsize=(15.7,8.7),facecolor=BG)
    fig.text(.04,.96,"Customer churn prediction | Telecom",fontsize=27,weight="bold",va="top")
    fig.text(.04,.88,f"Random Forest  •  UCI Iranian Churn  •  grouped holdout  •  selected threshold {m['selected_threshold']:.2f}",fontsize=12,color=MUTED)
    d=m["test_decisions"]["selected_tuned"];base=m["test_decisions"]["selected_default_0_5"]
    cards=[("Holdout customers",f"{m['test_rows']:,}"),("Churners identified",f"{d['tp']} / {m['test_churners']}"),
      ("Recall",f"{d['recall']:.1%}"),("Average precision",f"{m['test_score_metrics']['average_precision']:.3f}")]
    for i,(lab,val) in enumerate(cards):
        x=.04+i*.232
        fig.add_artist(FancyBboxPatch((x,.749),.211,.105,boxstyle="round,pad=.006,rounding_size=.012",transform=fig.transFigure,fc="white",ec="#D4E3E7",lw=1.1))
        fig.text(x+.014,.826,lab,color=MUTED,size=11.5,weight="bold");fig.text(x+.014,.772,val,color=TEAL,size=25,weight="bold")
    a=fig.add_axes([.10,.23,.31,.43],facecolor=BG)
    draw_conf(a,d,True);a.set_title(f"Test confusion matrix | threshold {m['selected_threshold']:.2f}",loc="left",pad=13,fontsize=15)
    b=fig.add_axes([.51,.435,.43,.23],facecolor=BG)
    b.set_title("Precision–recall trade-off on the test set",loc="left",pad=12,fontsize=15)
    x=np.arange(2);p=b.barh(x-.16,[base["precision"],base["recall"]],height=.28,color="#9AAFB8",label="Default 0.50")
    q=b.barh(x+.16,[d["precision"],d["recall"]],height=.28,color=TEAL,label=f"Selected {m['selected_threshold']:.2f}")
    b.set_yticks(x,["Precision","Recall"]);b.invert_yaxis();b.bar_label(p,labels=[f"{base['precision']:.1%}",f"{base['recall']:.1%}"],padding=4,fontsize=10)
    b.bar_label(q,labels=[f"{d['precision']:.1%}",f"{d['recall']:.1%}"],padding=4,fontsize=10,weight="bold")
    b.set_xlim(0,1.13);b.xaxis.set_major_formatter(PercentFormatter(1));b.grid(axis="x");b.legend(frameon=False,loc="upper left",bbox_to_anchor=(0,-.20),ncol=2,fontsize=10)
    fig.text(.51,.328,"Operational trade-off",fontsize=16,weight="bold")
    fig.text(.51,.285,f"{d['flagged']} customers flagged; {d['fp']} false positives; {d['fn']} missed churners.",fontsize=12)
    fig.text(.51,.246,f"At threshold 0.50: {base['flagged']} flagged, {base['fn']} missed churners.",fontsize=11,color=MUTED)
    fig.text(.51,.205,f"Test accuracy {d['accuracy']:.1%}  |  F1 {d['f1']:.3f}  |  ROC-AUC {m['test_score_metrics']['roc_auc']:.3f}",fontsize=12,color=TEAL,weight="bold")
    fig.text(.04,.098,"The threshold is selected on development scores; no campaign costs, response or incremental retention impact are observed.",fontsize=11.5,weight="bold")
    fig.text(.04,.057,"Historical single-cohort education model. Raw scores are not calibrated personal probabilities. Not approved for automated decisions.",fontsize=11,color=MUTED)
    fig.savefig(REPORTS/"customer_churn_prediction_overview.png",dpi=145,facecolor=BG)
    plt.close(fig)
def main():
    init();m=json.loads((REPORTS/"model_metrics.json").read_text())
    dev=pd.read_csv(DATA/"development_customers.csv")
    balance(pd.read_csv(REPORTS/"split_summary.csv"));eda_rates();usage(dev)
    cv_chart(pd.read_csv(REPORTS/"model_comparison.csv"));threshold_chart(pd.read_csv(REPORTS/"oof_threshold_search.csv"),m)
    curves(m);confusion(m);importance_chart(pd.read_csv(REPORTS/"permutation_importance.csv"));calibration(m);capacity();subgroup();dashboard(m)
    print("Saved eleven detail plots and overview.")
if __name__=="__main__":main()
