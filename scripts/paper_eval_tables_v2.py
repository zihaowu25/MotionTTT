
"""Version2 Table2 aggregation: independent common mathematical domain per metric.

Imports immutable v1 generation for Tables1/3/4 and all statistics. Predictions,
metric-core files, expected tasks, and the original v1 generator remain unchanged.
"""
from __future__ import annotations
import argparse,copy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import numpy as np
import paper_eval_tables as original
from motionttt.evaluation import paper_protocol as metrics
SOURCE=Path(__file__).resolve()
OUT=original.OUT
_original_markdown=original.markdown

def common_real_v2(streams):
    lookup={name:original.all_frames(rows) for name,rows in streams.items()}
    ids=set.intersection(*(set(x) for x in lookup.values())) if all(lookup.values()) else set()
    transformed={name:[] for name in streams};masks={}
    frame_counts={key:0 for key in original.REAL_METRICS}
    condition_counts={key:0 for key in original.REAL_METRICS}
    pa_undefined={name:0 for name in streams};pa_loss=0;position_equal=True
    for ident in sorted(ids):
        entries=[lookup[name][ident] for name in streams]
        for key in ["label_sha256","evaluator_sha256"]:
            known={row.get(key) for row in entries if row.get(key)}
            if len(known)>1:raise ValueError("Benchmark binding mismatch: "+key)
        lengths={len(row["framewise"].get("MVE_mm",[])) for row in entries}
        if len(lengths)!=1:raise ValueError("Real-video frame identity/length mismatch")
        length=lengths.pop()
        domains={}
        for key in original.REAL_METRICS:
            domain=np.ones(length,bool)
            for row in entries:
                arr=np.asarray([np.nan if x is None else x for x in row["framewise"][key]],np.float64)
                if len(arr)!=length:raise ValueError("Temporal values must use aligned frame centers")
                domain &= np.isfinite(arr)
            domains[key]=domain
            frame_counts[key]+=int(domain.sum());condition_counts[key]+=int(domain.any())
        position_equal &= np.array_equal(domains["MVE_mm"],domains["MPJPE_mm"])
        pa_loss+=int((domains["MVE_mm"]&~domains["PA_MPJPE_mm"]).sum())
        for name,row in zip(streams,entries):
            frame=row["framewise"]
            pa_undefined[name]+=sum(original.report.numeric(m) and not original.report.numeric(pa)
                for m,pa in zip(frame["MVE_mm"],frame["PA_MPJPE_mm"]))
        if not any(domain.any() for domain in domains.values()):continue
        masks[ident]=dict(per_metric_local_frames={k:np.flatnonzero(d).tolist() for k,d in domains.items()},
            position_local_frames=np.flatnonzero(domains["MVE_mm"]).tolist(),
            acceleration_local_centers=np.flatnonzero(domains["AccelerationError_m_s2"]).tolist())
        for name in streams:
            row=copy.deepcopy(lookup[name][ident]);row["metrics"]={};row["mask_counts"]={};row["error_sums"]={}
            for key,domain in domains.items():
                values=np.asarray([np.nan if x is None else x for x in row["framewise"][key]],np.float64)
                row["metrics"][key]=float(values[domain].mean()) if domain.any() else None
                row["mask_counts"][key]=int(domain.sum());row["error_sums"][key]=float(values[domain].sum())
            transformed[name].append(row)
    return transformed,dict(schema="paper_real_common_domains_v2",common_conditions=condition_counts["MVE_mm"],
        stream_count=len(streams),initial_condition_intersection=len(ids),
        position_frames=frame_counts["MVE_mm"],acceleration_centers=frame_counts["AccelerationError_m_s2"],
        per_metric_frame_counts=frame_counts,per_metric_condition_counts=condition_counts,
        MVE_MPJPE_domains_identical=bool(position_equal),PA_undefined_owned_frames_per_stream=pa_undefined,
        all_PA_undefined_counts_zero=all(value==0 for value in pa_undefined.values()),
        PA_additional_coverage_loss_relative_to_MVE_frames=pa_loss,
        PA_finiteness_does_not_filter_MVE_or_MPJPE=True,
        acceleration_domain_independent_of_PA_and_position_columns=True,masks=masks,
        positions="Each position metric uses its own all-stream common finite mathematical domain",
        PA="All-stream common PA-defined domain only; undefined PA never removes finite MVE/MPJPE",
        acceleration="All-stream common finite world-space acceleration centers, already true-time/valid-contiguous/owned",
        native_metrics_and_original_failure_denominators_preserved=True)

def markdown_v2(data):
    text=_original_markdown(data)
    text=text.replace("## Table 2 — EMDB1, common thirteen-stream frame subset",
                      "## Table 2 — EMDB1, per-metric common thirteen-stream domains")
    note=("Every metric column uses one fixed mathematical domain shared by all thirteen streams. "
          "MVE and MPJPE retain finite errors even when PA is undefined. Evaluated / Total refers to the MVE position domain; "
          "PA and acceleration coverage are reported separately.")
    table=data["table2"]
    domain=table["domain"]
    if table["status"]=="Ready":
        note+=" Measured PA frames: "+str(domain["per_metric_frame_counts"]["PA_MPJPE_mm"])
        note+="; acceleration centers: "+str(domain["per_metric_frame_counts"]["AccelerationError_m_s2"])+"."
        note+=" PA-only coverage loss relative to MVE: "+str(domain["PA_additional_coverage_loss_relative_to_MVE_frames"])+" frames."
    text=text.replace("## Table 2 — EMDB1, per-metric common thirteen-stream domains",
                      "## Table 2 — EMDB1, per-metric common thirteen-stream domains"+chr(10)+chr(10)+note)
    text=text.replace("## Table 1 — independent_7source","## Table 1 — Observed 7-source Re-evaluation")
    scope=("All seven sources/84 conditions were previously observed; this is a TTT-training-source-disjoint re-evaluation, "
           "not an unseen or prospectively sealed generalization test. Pretrained-backbone overlap remains unverified.")
    text=text.replace("## Table 1 — Observed 7-source Re-evaluation",
                      "## Table 1 — Observed 7-source Re-evaluation"+chr(10)+chr(10)+scope)
    return text

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--records",type=Path,default=OUT/"expected_all_records.jsonl")
    p.add_argument("--external",type=Path,default=OUT/"external_baselines/score_manifest.json")
    p.add_argument("--output",type=Path,default=OUT/"report/tables_v2")
    p.add_argument("--bootstrap",type=int,default=10000);args=p.parse_args()
    original.common_real=common_real_v2
    original.markdown=markdown_v2
    sys.argv=[str(SOURCE),"--records",str(args.records),"--external",str(args.external),"--output",str(args.output),"--bootstrap",str(args.bootstrap)]
    original.main()
    path=args.output/"tables.json";data=metrics.read(path)
    data["schema"]="paper_table_statistics_v2"
    data["source_sha256"]=metrics.sha(SOURCE)
    data["original_table_source_sha256"]=metrics.sha(original.__file__)
    data["table2_aggregation_version"]="Independent all-method mathematical domain for each metric"
    meta=OUT/"report/tables/display_metadata.json"
    if meta.is_file():data["display_metadata"]=metrics.read(meta)
    metrics.write(path,data)
    migration=dict(schema="paper_table2_aggregation_migration_v2",source_sha256=metrics.sha(SOURCE),
        original_source_sha256=metrics.sha(original.__file__),metric_core_sha256=metrics.sha(metrics.__file__),
        scope="Only Table2 common metric domains corrected; Tables1/3/4 import the unchanged v1 numerical code",
        reason="PA degeneracy must not delete finite MVE/MPJPE; acceleration retains its independent mathematical centers",
        old_source_and_outputs_retained=True,predictions_unchanged=True,expected_tasks_unchanged=True,
        no_threshold_or_model_selection_change=True,new_output=str(args.output))
    metrics.write(args.output/"aggregation_migration.json",migration)
    print("PAPER_TABLE2_V2",str(args.output),data["table2"]["status"],flush=True)

if __name__=="__main__":main()
