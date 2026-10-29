
"""Generic controlled-panel tables; keeps the v2 per-metric real-video protocol."""
from __future__ import annotations
import argparse,csv,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_tables as base
import paper_eval_tables_v2 as real_v2
import paper_eval_report as report
from motionttt.evaluation import paper_protocol as metrics
OUT=base.OUT;SOURCE=Path(__file__).resolve()
KNOWN_SCOPES={
 "observed_development":dict(display_name="Observed BEDLAM Development",previously_observed=True,
     unseen_generalization_claim_allowed=False),
 "independent_7source":dict(display_name="Observed 7-source Re-evaluation",previously_observed=True,
     unseen_generalization_claim_allowed=False)}
def load_declared_records(path,case_registries=()):
    registry={}
    for rp in case_registries:
        payload=metrics.read(rp)
        for entry in payload.get("cases",[]):
            name=entry["name"]
            if name in registry and registry[name].get("id")!=entry.get("id"):
                raise ValueError("Declared case registries conflict")
            registry[name]=entry
    text=Path(path).read_text()
    if text.lstrip().startswith("["):items=__import__("json").loads(text)
    else:items=[__import__("json").loads(line) for line in text.splitlines() if line.strip()]
    rows=base.load_main(path)
    if len(rows)!=len(items):raise ValueError("Expected records were dropped")
    repaired=0
    for row,item in zip(rows,items):
        name=item.get("case") or Path(item["case_json"]).stem
        if name in registry:
            metadata=registry[name]
            for key in ["id","dataset","source_group","subject","part"]:
                value=metadata.get(key)
                if value is None:continue
                actual=row.get(key)
                if actual in [None,"None"] or not Path(item["case_json"]).is_file():row[key]=value
                elif actual!=value:raise ValueError("Materialized case differs from declaration: "+name+"/"+key)
        declared=item.get("panel") or item.get("config",{}).get("panel")
        if declared:
            previous=row.get("panel")
            if previous!=declared:
                if previous not in [None,row.get("dataset"),"bedlam","emdb"]:
                    raise ValueError("Explicit score panel disagrees with declared manifest")
                repaired+=1
            row["panel"]=declared
    return rows,repaired

def controlled_panels(records):
    """Use every declared case, including pending/failure; never select by error."""
    ids={}
    for row in records:
        if row.get("dataset")=="bedlam":
            panel=row.get("panel")
            if not panel:raise ValueError("BEDLAM evaluation record lacks panel identity")
            ids.setdefault(panel,set()).add(row["id"])
    order={"observed_development":0,"independent_7source":1,"prospective_new_sources":2}
    return [(panel,len(ids[panel])) for panel in sorted(ids,key=lambda x:(order.get(x,3),x))]

def scope_metadata(panels,registry=None):
    scopes={}
    for panel,total in panels:
        scopes[panel]=dict(KNOWN_SCOPES.get(panel,dict(display_name="New-source Evaluation",
            previously_observed=None,unseen_generalization_claim_allowed=False,scope_review_pending=True)),
            declared_conditions=total,technical_panel_id=panel)
    proof=None
    if registry:
        path=Path(registry).resolve()
        if not path.is_relative_to(OUT.resolve()):raise ValueError("Scope registry must be run-local metadata")
        value=metrics.read(path)
        for panel,item in value.get("panels",{}).items():
            if panel not in scopes:raise ValueError("Scope registry includes an undeclared panel")
            for binding in item.get("evidence",[]):
                p=Path(binding["path"])
                if not p.is_absolute():p=OUT/p
                if not p.resolve().is_relative_to(OUT.resolve()) or p.suffix!=".json":
                    raise ValueError("Scope evidence must be bounded run-local JSON")
                if metrics.sha(p)!=binding["sha256"]:raise ValueError("Scope evidence checksum differs")
            if item.get("unseen_generalization_claim_allowed") and item.get("source_exposure_review_complete") is not True:
                raise ValueError("Unseen scope requires an explicit completed source-exposure review")
            if panel=="independent_7source" and (item.get("previously_observed") is False or item.get("unseen_generalization_claim_allowed")):
                raise ValueError("Historical observed7-source scope cannot be relabelled unseen")
            scopes[panel].update(item)
        proof=dict(path=str(path),sha256=metrics.sha(path))
    return scopes,proof

def render(data):
    text=real_v2.markdown_v2(data)
    for panel,info in data["controlled_panel_scope"].items():
        text=text.replace("## Table 1 — "+panel,"## Table 1 — "+info["display_name"])
    return text

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--records",type=Path,default=OUT/"expected_all_records.jsonl")
    p.add_argument("--external",type=Path,default=OUT/"external_baselines/score_manifest.json")
    p.add_argument("--output",type=Path,default=OUT/"report/tables_v3")
    p.add_argument("--scope-registry",type=Path);p.add_argument("--case-registry",type=Path,action="append",default=[]);p.add_argument("--bootstrap",type=int,default=10000);args=p.parse_args()
    begin=time.monotonic();records,repaired=load_declared_records(args.records,args.case_registry);external,external_info=base.load_external(args.external)
    panels=controlled_panels(records)
    if not panels:raise ValueError("No declared BEDLAM panel")
    scopes,registry=scope_metadata(panels,args.scope_registry)
    table1={panel:base.controlled_groups(records,panel,total,args.bootstrap) for panel,total in panels}
    # Only this CPU aggregation process selects the v2 mathematical-domain function.
    base.common_real=real_v2.common_real_v2
    table2=base.real_table(records,external,external_info,args.bootstrap)
    table3=base.ablation_groups(records,args.bootstrap);table4,direct=base.mechanism_groups(records,args.bootstrap)
    data=dict(schema="paper_table_statistics_v2",table_generator_version=3,controlled_scope_dynamic=True,
        source_sha256=metrics.sha(SOURCE),original_table_source_sha256=metrics.sha(base.__file__),
        table2_aggregation_source_sha256=metrics.sha(real_v2.__file__),report_source_sha256=metrics.sha(report.__file__),
        metric_source_sha256=metrics.sha(metrics.__file__),expected_records_sha256=metrics.sha(args.records),
        record_count=len(records),external_count=len(external),bootstrap_repeats=args.bootstrap,
        controlled_panel_scope=scopes,scope_registry=registry,case_registry_inputs=[dict(path=str(rp),sha256=metrics.sha(rp)) for rp in args.case_registry],legacy_panel_fallbacks_repaired=repaired,panel_identity_source="Predeclared expected manifest, not missing legacy case.panel fallback",table1=table1,table2=table2,table3=table3,
        table4=dict(rows=table4,factorial_direct_comparisons=direct),predictions_selected_by_metrics=False,
        missing_seeds_never_filled=True,group_ci_and_seed_sd_are_distinct=True,
        table2_aggregation_version="Independent all-method mathematical domain per metric",
        cost_policy=dict(advantages_not_claimed=True,online_receipt_seconds="Full trajectory, not formal K3 latency",
            trace_seconds="Support forward/backward",sidecar_seconds="Generation/conversion/NPZ IO combined; cached Frozen0 is not free sampling",
            shared_device_wall_time="Concurrent, never dedicated-device or end-to-end latency"),
        seconds=time.monotonic()-begin)
    display=OUT/"report/tables/display_metadata.json"
    if display.is_file():data["display_metadata"]=metrics.read(display)
    args.output.mkdir(parents=True,exist_ok=True)
    metrics.write(args.output/"tables.json",data);metrics.write(args.output/"table2_common_frame_mask.json",table2["domain"])
    (args.output/"table_fragments.txt").write_text(render(data)+chr(10))
    fields=["panel","dataset","backbone","method","variant","training_budget","N","K","train_seed","id","source_group",
        "subject","status","prediction_status","prediction_sha256",base.H,base.C,base.A]+list(base.REAL_METRICS)
    with (args.output/"table_case_metrics.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for row in records+external:
            writer.writerow({key:row.get("metrics",{}).get(key) if key in [base.H,base.C,base.A]+list(base.REAL_METRICS)
                             else row.get(key) for key in fields})
    metrics.write(args.output/"aggregation_migration.json",dict(schema="paper_generic_scope_aggregation_v3",
        source_sha256=metrics.sha(SOURCE),original_v1_source_sha256=metrics.sha(base.__file__),
        v2_real_aggregation_source_sha256=metrics.sha(real_v2.__file__),expected_manifest_sha256=metrics.sha(args.records),
        declared_panel_counts=dict(panels),all_declared_pending_failed_cases_retained=True,
        old_source_and_outputs_retained=True,no_prediction_or_metric_core_changed=True,
        table3_table4_functions_unchanged=True))
    print("PAPER_TABLES_GENERIC_SCOPE",dict(panels),str(args.output),flush=True)
if __name__=="__main__":main()
