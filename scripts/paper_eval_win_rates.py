"""Derived, explicit seed/source ordering for the unchanged paper win-rate statistic."""
from __future__ import annotations
import argparse,collections,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_report as report
import paper_eval_tables_v3 as tables
from motionttt.evaluation import paper_protocol as metrics
OUT=tables.OUT;SOURCE=Path(__file__).resolve()
EPSILON=1e-6
METRICS=["PVE_H_Full_mm","PVE_Clear_Full_mm","PVE_All_Full_mm","MPJPE_mm","PA_MPJPE_mm","MVE_mm","AccelerationError_m_s2"]
def win_detail(rows,reference,metric):
    values,common=report.paired_values(rows,reference,metric)
    seeds=report.seed_set(rows);groups=sorted({v["source"] for v in values})
    per_seed={}
    for seed in seeds:
        means=report.group_mean((v["source"],v["delta"]) for v in values if v["seed"]==seed)
        wins=sum(v>EPSILON for v in means.values());ties=sum(abs(v)<=EPSILON for v in means.values())
        per_seed[str(seed)]=dict(source_or_subject_gain=means,groups=len(means),wins=wins,ties=ties,
            losses=len(means)-wins-ties,win_rate_pct=100*wins/len(means) if means else None)
    averaged={g:float(np.mean([per_seed[str(seed)]["source_or_subject_gain"][g] for seed in seeds])) for g in groups}
    wins=sum(v>EPSILON for v in averaged.values())
    individual=[per_seed[str(s)]["win_rate_pct"] for s in seeds]
    return dict(common_paired_conditions=len(common),common_paired_condition_ids=sorted(common),groups=len(groups),
        expected_seeds=list(seeds),present_seeds=sorted({r["train_seed"] for r in rows}),
        epsilon_numeric_metric_units=EPSILON,metric_units="mm" if metric.endswith("_mm") else "m/s^2" if metric=="AccelerationError_m_s2" else "declared metric units",
        table_statistic="Threshold source/subject gain AFTER averaging the independent seed-specific gains",
        table_source_or_subject_win_rate_pct=100*wins/len(groups) if groups else None,
        table_group_wins=wins,table_group_denominator=len(groups),
        seed_average_gain_per_group=averaged,per_seed=per_seed,
        mean_individual_seed_win_rate_pct=float(np.mean(individual)) if individual and all(v is not None for v in individual) else None,
        alternative_statistic="Average the independent seed-specific source/subject win rates AFTER thresholding",
        alternative_is_not_the_paper_table_statistic=True,
        no_prediction_ensemble=True,no_case_or_seed_selected_by_gain=True)
def selected(row):
    return ((row["method"] in ["fixed","meta"] and row["K"]>0) or
            (row["method"]=="static" and row["K"]==0) or
            (row["method"]=="state_optimization" and row["K"]==10) or
            row["method"]=="extra_sampling")
def build(records):
    grouped=collections.defaultdict(list)
    for row in records:
        if selected(row):grouped[report.group_id(row)].append(row)
    results=[]
    for key,rows in sorted(grouped.items()):
        target=rows[0]
        references=[("Frozen",report.frozen_rows(records,target)),
                    ("Default Fixed-Basis TTT",report.fixed_reference(records,target)),
                    ("Matched Fixed-Basis TTT",report.fixed_reference(records,target,matched=True))]
        if target["method"]=="meta" and target["training_budget"]==128:
            for before,after in [("M00","M01"),("M10","M11"),("M00","M10"),("M01","M11")]:
                if target["variant"]!=after:continue
                ref=[r for r in records if all(r.get(k)==target.get(k) for k in ["panel","dataset","backbone","N","K","training_budget","sampling_steps","method"]) and r["variant"]==before]
                references.append((before+" to "+after,ref))
        for label,reference in references:
            if not reference:continue
            details={metric:win_detail(rows,reference,metric) for metric in METRICS
                if any(report.numeric(r["metrics"].get(metric)) for r in rows+reference)}
            results.append(dict(configuration=report.descriptor(target),reference=label,
                comparison_seed_and_condition_domains_are_paired=True,metrics=details))
    return results
def main():
    p=argparse.ArgumentParser();p.add_argument("--records",type=Path,default=OUT/"expected_all_records_v2.jsonl")
    p.add_argument("--case-registry",type=Path,action="append",default=[])
    p.add_argument("--output",type=Path,default=OUT/"report/win_rate_semantics.json")
    p.add_argument("--require-complete",action="store_true");a=p.parse_args()
    begin=time.monotonic();rows,repaired=tables.load_declared_records(a.records,a.case_registry)
    pending=sum(r.get("status") in [None,"pending","running","queued","waiting_dependencies"] for r in rows)
    data=dict(schema="paper_win_rate_ordering_v1",complete=pending==0,source_sha256=metrics.sha(SOURCE),
        original_report_source_sha256=metrics.sha(report.__file__),original_table_loader_source_sha256=metrics.sha(tables.__file__),
        expected_manifest_path=str(a.records),expected_manifest_sha256=metrics.sha(a.records),record_count=len(rows),
        pending_records=pending,legacy_panel_fallbacks_repaired=repaired,
        sign_definition="Paired gain = reference error minus candidate error",
        displayed_table_ordering="Within group: condition mean, then seed mean, then threshold greater than1e-6 in metric units; equal weight across common paired source/subject groups",
        ECDF_ordering="Per-seed source-weighted case ECDF first, then average independent seed CDFs",
        denominator="Metric-specific all-seed paired case intersection; source/subject count and each seed denominator explicitly stored",
        original_prediction_metric_or_table_values_modified=False,comparisons=build(rows),seconds=time.monotonic()-begin)
    metrics.write(a.output,data)
    print("WIN_RATE_ORDERING",len(data["comparisons"]),"pending",pending,str(a.output))
    if a.require_complete and not data["complete"]:raise SystemExit(2)
if __name__=="__main__":main()
