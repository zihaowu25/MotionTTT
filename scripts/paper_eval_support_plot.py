"""Budget-labelled support plots from unchanged, fully materialized statistics."""
from __future__ import annotations
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from motionttt.evaluation import paper_protocol as io
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1";SOURCE=Path(__file__).resolve()
def main():
    p=argparse.ArgumentParser();p.add_argument("--backbone",choices=["duomo","genmo"],required=True);a=p.parse_args()
    bone=a.backbone;plot=OUT/"report/plots";stats_path=plot/(bone+"_support_statistics.json")
    state_path=OUT/"report"/(bone+"_support_curve_export.json")
    metadata=io.read(state_path);stats=io.read(stats_path)
    assert metadata["complete"] and metadata["states"]==9856 and len(stats["records"])==12
    assert metadata["actual_strict_common_conditions"]==len(stats["common_conditions"])
    data=[stats_path,plot/(bone+"_support_statistics.csv")]
    before={str(x):io.sha(x) for x in data}
    # Preserve the original figure and review bytes as an explicitly superseded visual version.
    archive=OUT/"report/plot_versions"/(bone+"_support_before_budget_labels")
    archive.mkdir(parents=True,exist_ok=True);old=[]
    for ext in ["pdf","png"]:
        q=plot/(bone+"_support_analysis."+ext)
        if q.exists():
            dest=archive/q.name
            if dest.exists():assert io.sha(dest)==io.sha(q),"A visual version was already archived with different bytes"
            else:shutil.copy2(q,dest)
            old.append(dict(original_path=str(q),archived_path=str(dest),sha256=io.sha(dest)))
    old_hashes={x["sha256"] for x in old};archived_reviews=[]
    visual=OUT/"visual_audit"
    for q in visual.glob("*.json"):
        text=q.read_text()
        if any(h in text for h in old_hashes):
            dest=archive/q.name
            if not dest.exists():shutil.copy2(q,dest)
            else:assert io.sha(q)==io.sha(dest)
            archived_reviews.append(dict(original_path=str(q),archived_path=str(dest),sha256=io.sha(dest)))
    if not (archive/state_path.name).exists():shutil.copy2(state_path,archive/state_path.name)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"legend.fontsize":8,
        "pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":200})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),layout="constrained")
    definitions=[("Fixed K=3",[(1,3),(2,3),(4,3)]),
                 ("Matched Support Evaluations",[(1,12),(2,6),(4,3)])]
    palette={"fixed":"#4477AA","meta":"#EE7733"};budget_labels=[]
    for ax,(mode,pairs) in zip(axes,definitions):
        for method in ["fixed","meta"]:
            selected=[]
            for N,K in pairs:
                rows=[r for r in stats["records"] if r["mode"]==mode and r["method"]==method and r["N"]==N and r["K"]==K]
                assert len(rows)==1;selected.append(rows[0])
                if mode=="Matched Support Evaluations":assert N*K==12
            means=[r["mean"] for r in selected]
            ax.plot([N for N,K in pairs],means,marker="o",markersize=3,color=palette[method],
                label="Fixed-Basis TTT" if method=="fixed" else "Meta + TTT")
            lo=[r["ci_low"] if r["ci_low"] is not None else np.nan for r in selected]
            hi=[r["ci_high"] if r["ci_high"] is not None else np.nan for r in selected]
            ax.fill_between([N for N,K in pairs],lo,hi,color=palette[method],alpha=.14,linewidth=0)
            if method=="meta":
                for (N,K),y,row in zip(pairs,means,selected):
                    if y is None:continue
                    available=f"{row['support_available_pct']:.0f}% available"
                    label=(f"K={K}\n"+available) if mode=="Matched Support Evaluations" else available
                    ax.annotate(label,(N,y),xytext=(0,6),textcoords="offset points",ha="center",fontsize=6)
                    if mode=="Matched Support Evaluations":budget_labels.append(dict(N=N,K=K,N_times_K=12,text=label))
        title=mode if mode=="Fixed K=3" else "Matched Support Evaluations ($N\\times K=12$)"
        ax.set_title(title,loc="left");ax.set_xlabel("Number of Support Tasks, N")
        ax.set_ylabel("Hidden-region PVE Reduction (mm)");ax.set_xticks([1,2,4]);ax.axhline(0,color=".4",lw=.8)
        ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
        if not stats["common_conditions"]:ax.text(.5,.5,"NA: no common available cases",ha="center",transform=ax.transAxes)
    axes[0].legend(frameon=False,fontsize=7)
    fig.suptitle(f"{bone.upper()}: {len(stats['common_conditions'])} common conditions; matched count is not matched time",fontsize=8)
    for ext in ["pdf","png"]:fig.savefig(plot/(bone+"_support_analysis."+ext),bbox_inches="tight")
    plt.close(fig)
    assert before=={str(x):io.sha(x) for x in data},"Plot authoring must not change scientific CSV/JSON"
    exports=[dict(path=str((plot/(bone+"_support_analysis."+ext)).resolve()),
        sha256=io.sha(plot/(bone+"_support_analysis."+ext)),bytes=(plot/(bone+"_support_analysis."+ext)).stat().st_size) for ext in ["pdf","png"]]
    result=dict(schema="paper_support_budget_labels_v2",complete=True,backbone=bone,source_sha256=io.sha(SOURCE),
        data_files=[dict(path=x,sha256=h) for x,h in before.items()],scientific_data_bytes_unchanged=True,
        prior_visual_version=old,prior_review_bytes_archived=archived_reviews,
        exports=exports,right_panel_point_labels=budget_labels,right_panel_NK_budget=12,
        budget_is_not_latency_or_FLOPs=True,training_N=2,training_K=3,
        metadata_historical_export_archived=True,root_new_visual_review_pending=True,time=time.time())
    target=OUT/"report"/(bone+"_support_label_v2_export.json");io.write(target,result)
    print("SUPPORT_BUDGET_LABELS_V2",json.dumps(exports),flush=True)
if __name__=="__main__":main()
