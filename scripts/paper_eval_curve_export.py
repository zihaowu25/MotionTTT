"""Direct per-condition paper-curve data from immutable sealed scores/receipts."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_report as report
from motionttt.evaluation import paper_protocol as metrics
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1";SOURCE=Path(__file__).resolve()
EPSILON=1e-8
FIELDS=["backbone","dataset","panel","method","variant","configuration_id","training_budget","N","K","train_seed",
"id","case","source_group","subject","status","prediction_status","fallback_reason","support_available","actual_updates",
"requested_loss_state","loss_state","published_weight_state","support_loss","support_loss_W0","normalized_support_loss",
"normalized_support_loss_defined","normalized_support_loss_NA_reason","root_exact","case_sha256","prediction_sha256",
"prediction_receipt_sha256","evaluator_sha256","checkpoint_sha256","basis_sha256","input_sha256","support_sha256",
"binding_sha256","source_files_manifest_sha256","score_path","score_sha256","prediction_sidecar_path",
"prediction_sidecar_sha256","case_json","full_trajectory_wall_seconds","generation_conversion_npz_wall_seconds",
"peak_memory_GiB"]
def key(row):return row["method"],row["train_seed"],row["id"]
def convert(records):
    initial={key(r):r for r in records if r["K"]==0}
    if len(initial)!=sum(r["K"]==0 for r in records):raise ValueError("Duplicate zero-weight curve state")
    metric_names=sorted({m for r in records for m in r["metrics"]})
    rows=[]
    for row in records:
        out={k:row.get(k) for k in FIELDS}
        ref=initial.get(key(row));ratio=None
        if not ref:reason="Missing declared W0 state"
        elif not report.numeric(ref.get("support_loss")) or ref["support_loss"]<=EPSILON:reason="Initial objective unavailable or not a reliable normalization denominator"
        elif not report.numeric(row.get("support_loss")):reason="Objective at requested published state unavailable"
        elif ref.get("loss_state")!=0 or row.get("loss_state")!=row.get("published_weight_state"):reason="Loss does not belong to the published weight state"
        else:ratio=row["support_loss"]/ref["support_loss"];reason=None
        out.update(support_loss_W0=ref.get("support_loss") if ref else None,
            normalized_support_loss=ratio,normalized_support_loss_defined=ratio is not None,
            normalized_support_loss_NA_reason=reason)
        checkpoint=row.get("checkpoint") or {}
        out["basis_sha256"]=checkpoint.get("basis_sha256")
        # No dynamic source or body tensors are copied; SHA-bind the original immutable metadata.
        if row.get("source_files"):
            out["source_files_manifest_sha256"]=hashlib.sha256(json.dumps(row["source_files"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        score=Path(row["output"]);out["score_path"]=str(score);out["score_sha256"]=metrics.sha(score)
        side=Path(row["prediction"]).with_suffix(".json")
        out["prediction_sidecar_path"]=str(side) if side.exists() else None
        out["prediction_sidecar_sha256"]=metrics.sha(side) if side.exists() else None
        out["full_trajectory_wall_seconds"]=row.get("adaptation_seconds")
        out["generation_conversion_npz_wall_seconds"]=row.get("generation_seconds")
        out.update({m:row["metrics"].get(m) for m in metric_names})
        for field,value in list(out.items()):
            if isinstance(value,(dict,list)):out[field]=json.dumps(value,sort_keys=True,separators=(",",":"))
        rows.append(out)
    return rows,metric_names
def main():
    p=argparse.ArgumentParser();p.add_argument("--backbone",choices=["duomo","genmo","both"],default="both")
    p.add_argument("--output",type=Path,default=OUT/"report/plots");a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    for bone in ["duomo","genmo"] if a.backbone=="both" else [a.backbone]:
        manifest=OUT/"report"/(bone+"_curve_records.jsonl");records=report.load_records(None,manifest)
        assert len(records)==5376 and len({r["id"] for r in records})==224
        if any(r.get("status") in [None,"pending","queued","running"] for r in records):raise ValueError("Curve grid not terminal")
        rows,names=convert(records);path=a.output/(bone+"_curve_case_metrics.csv")
        report.write_csv(path,rows,FIELDS+names)
        # Independently aggregate the exported ratios back to the already-published curve statistic.
        checks=[]
        for method in ["fixed","meta"]:
            initial=report.curve_groups(records,bone,"observed_development",method,0)
            for K in report.MAIN_K:
                original=report.normalized_loss_summary(report.curve_groups(records,bone,"observed_development",method,K),initial,100)
                selected=[r for r in rows if r["method"]==method and r["K"]==K]
                converted=[dict(r,metrics={"normalized_loss":r["normalized_support_loss"]} if r["normalized_support_loss_defined"] else {}) for r in selected]
                derived=report.absolute(converted,"normalized_loss")
                assert original["evaluated_conditions"]==derived["common_evaluated_conditions"]
                assert (original["mean"] is None and derived["mean"] is None) or abs(original["mean"]-derived["mean"])<1e-12
                checks.append(dict(method=method,K=K,normalized_loss_mean=derived["mean"],conditions=derived["common_evaluated_conditions"]))
        metrics.write(a.output/(bone+"_curve_case_metrics_export.json"),dict(schema="paper_curve_condition_export_v1",complete=True,
            source_sha256=metrics.sha(SOURCE),report_source_sha256=metrics.sha(report.__file__),input_manifest=dict(path=str(manifest),sha256=metrics.sha(manifest)),
            CSV=dict(path=str(path.resolve()),sha256=metrics.sha(path),rows=len(rows),bytes=path.stat().st_size),metric_columns=names,
            actual_losses_and_metrics_materialized=True,missing_losses_not_imputed=True,
            normalized_loss_formula="L at the actual published W state divided by its same-case/same-basis/same-seed actual L(W0); denominator >1e-8",
            requested_K_and_published_state_retained_separately=True,loss_state_and_published_state_checked=True,
            normalized_loss_reaggregation_matches_frozen_reporter=checks,
            timing_semantics="full_trajectory_wall_seconds is complete K10 trajectory, not K3 latency; generation field combines generation/body conversion/NPZ IO; cache hits may be zero",
            no_prediction_score_or_reviewed_figure_modified=True))
        print("CURVE_CASE_CSV",bone,len(rows),path,metrics.sha(path),flush=True)
if __name__=="__main__":main()
