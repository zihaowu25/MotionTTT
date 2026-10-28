
"""Paper table statistics from sealed predictions; never selects model settings."""
from __future__ import annotations
import argparse,collections,copy,csv,json,math,sys,time
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import numpy as np
import paper_eval_report as report
from motionttt.evaluation import paper_protocol as metrics
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"
H="PVE_H_Full_mm";C="PVE_Clear_Full_mm";A="PVE_All_Full_mm"
POSITION=("MPJPE_mm","PA_MPJPE_mm","MVE_mm")
REAL_METRICS=POSITION+("AccelerationError_m_s2",)
EXPECTED_SEEDS=(11,29,47)
PENDING={"pending","running","queued","missing","waiting_dependencies",None}
@lru_cache(maxsize=60000)
def cached_read(path):return metrics.read(str(path))

def terminal(row):
    return row.get("status") not in PENDING

def load_main(path):
    original=report.read
    report.read=cached_read
    try:rows=report.load_records(manifest=path)
    finally:report.read=original
    for row in rows:
        if not terminal(row) and row.get("online_receipt") and Path(row["online_receipt"]).is_file():
            rec=cached_read(row["online_receipt"])
            if rec.get("complete") and rec.get("status") in ["input_unavailable","native_prediction_unavailable"]:
                row["status"]=rec["status"];row["failure"]=rec.get("failure")
    return rows

def load_external(path):
    if not Path(path).is_file():return [],dict(status="Pending",expected=630,available=0,path=str(path))
    manifest=cached_read(path);rows=[]
    for entry in manifest["entries"]:
        if metrics.sha(entry["path"])!=entry["sha256"]:raise ValueError("External score changed")
        row=dict(cached_read(entry["path"]));row["_score_path"]=entry["path"]
        # Keep native method labels/provenance; comparison streams use backbone identifiers.
        row["external_method"]=entry["method"]
        rows.append(report.normalize(row))
    return rows,dict(status="Ready" if manifest.get("complete") and len(rows)==630 else "Pending",
        expected=630,available=len(rows),path=str(path),sha256=metrics.sha(path))

def select(rows,**wanted):
    return [row for row in rows if all(row.get(key)==value for key,value in wanted.items())]

def seed_values(rows):
    if not rows:return []
    return list(report.seed_set(rows))

def coverage(rows,total,seeds,metric=H):
    keyed={(r["id"],r["train_seed"]):r for r in rows}
    ids=sorted({r["id"] for r in rows})
    status=collections.Counter(r.get("status","unknown") for r in keyed.values())
    expected=total*len(seeds)
    terminal_count=sum(terminal(r) for r in keyed.values())
    complete=len(ids)==total and all((i,s) in keyed and terminal(keyed[(i,s)]) for i in ids for s in seeds)
    common=set(ids)
    for s in seeds:
        common &= {r["id"] for r in rows if r["train_seed"]==s and report.numeric(r.get("metrics",{}).get(metric))}
    fallback_ids={r["id"] for r in rows if r.get("prediction_status")=="fallback" or r.get("status")=="fallback"}
    na_ids={r["id"] for r in rows if r.get("status")=="ready" and metric in r.get("metrics",{}) and not report.numeric(r["metrics"][metric])}
    fail_ids={r["id"] for r in rows if terminal(r) and r.get("status")!="ready"}
    available={s:{r["id"] for r in rows if r["train_seed"]==s and r.get("support_available") is True} for s in seeds}
    all_available=set.intersection(*available.values()) if available else set()
    return dict(protocol_complete=complete,total_conditions=total,expected_seeds=list(seeds),expected_seed_conditions=expected,
        observed_seed_conditions=len(keyed),terminal_seed_conditions=terminal_count,scored_seed_conditions=sum(bool(r.get("metrics")) for r in keyed.values()),
        statuses=dict(status),evaluated_common_conditions=len(common),evaluated_common_ids=sorted(common),
        fallback_conditions_any_seed=len(fallback_ids),fallback_seed_conditions=sum(r.get("prediction_status")=="fallback" for r in keyed.values()),
        NA_conditions_any_seed=len(na_ids),failure_conditions_any_seed=len(fail_ids),
        available_support_conditions_all_seeds=len(all_available),support_availability_pct=100*len(all_available)/total if total else None,
        support_availability_per_seed={str(s):len(v) for s,v in available.items()},missing_seeds=sorted(set(seeds)-{r["train_seed"] for r in rows}),
        grouping="Source equal for BEDLAM; subject equal for real video",
        counts_do_not_treat_seed_conditions_as_independent_samples=True)

def abs_stats(rows,metric):
    if not rows:return dict(mean=None,seed_sd=None,common_evaluated_conditions=0,per_seed={})
    result=report.absolute(rows,metric)
    result["common_ids"]=sorted(report.common_ids(rows,metric))
    result["value_status"]="Unavailable" if result["mean"] is None and any(terminal(r) and r.get("status")!="ready" for r in rows) else "NA"
    return result

def pair_stats(rows,reference,metric,repeats):
    if not rows or not reference:return dict(mean=None,ci95=None,evaluated_conditions=0,groups=0,common_ids=[])
    result=report.paired(rows,reference,metric,repeats)
    _,common=report.paired_values(rows,reference,metric)
    result["common_ids"]=sorted(common)
    vals=list(result.get("per_seed",{}).values())
    result["seed_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 and all(report.numeric(v) for v in vals) else None
    return result

def row_summary(rows,total,seeds,reference=None,frozen=None,repeats=10000,columns=(H,C,A)):
    cov=coverage(rows,total,seeds,columns[0]);done=cov["protocol_complete"]
    result=dict(status="Ready" if done else "Pending",coverage=cov,
        absolute={k:abs_stats(rows,k) for k in columns},configuration_ids=sorted({r.get("configuration_id") for r in rows if r.get("configuration_id")}),
        raw_score_paths=sorted({r.get("_score_path",r.get("output")) for r in rows if r.get("_score_path",r.get("output"))}))
    if reference is not None:
        result["paired_reference"]={k:pair_stats(rows,reference,k,repeats) if done and coverage(reference,total,seed_values(reference),k)["protocol_complete"] else
                                    dict(mean=None,ci95=None,status="Pending reference/candidate") for k in columns}
    if frozen is not None:
        result["paired_frozen"]={k:pair_stats(rows,frozen,k,repeats) if done and coverage(frozen,total,seed_values(frozen),k)["protocol_complete"] else
                                 dict(mean=None,ci95=None,status="Pending reference/candidate") for k in columns}
    result["statistics_are_partial_until_protocol_complete"]=not done
    return result

def controlled_groups(records,panel,total,repeats):
    rows=select(records,panel=panel,dataset="bedlam")
    result=[]
    for bone in ["duomo","genmo"]:
        base=dict(panel=panel,dataset="bedlam",backbone=bone)
        fixed=select(rows,backbone=bone,method="fixed",variant="default",N=2,K=3,training_budget=0,sampling_steps=50)
        frozen=report.frozen_rows(rows,base)
        groups=[("Frozen",frozen,[0]),("Extra Sampling",select(rows,backbone=bone,method="extra_sampling",K=0,sampling_steps=100),[0]),
                ("Fixed-Basis TTT",fixed,[0]),("Meta + TTT",select(rows,backbone=bone,method="meta",variant="default",N=2,K=3,training_budget=1024,sampling_steps=50),list(EXPECTED_SEEDS))]
        for label,q,seeds in groups:
            x=row_summary(q,total,seeds,frozen=frozen if label!="Frozen" else None,repeats=repeats)
            x.update(backbone=bone,label=label,panel=panel,total=total,comparison_scope="Within backbone and panel")
            result.append(x)
    return result

def ablation_groups(records,repeats):
    rows=select(records,panel="observed_development",dataset="bedlam");out=[]
    for bone in ["duomo","genmo"]:
        variants=[("default","Default"),("direct","Direct 2D"),("translation","Translation Only")]
        if bone=="genmo":variants.append(("visible_off","Visible Off"))
        variants.append(("cross_video","Cross-Video Supports"))
        base=dict(panel="observed_development",dataset="bedlam",backbone=bone)
        frozen=report.frozen_rows(rows,base)
        fixed=select(rows,backbone=bone,method="fixed",variant="default",N=2,K=3,training_budget=0,sampling_steps=50)
        for variant,label in variants:
            q=select(rows,backbone=bone,method="fixed",variant=variant,N=2,K=3,training_budget=0,sampling_steps=50)
            x=row_summary(q,224,[0],reference=fixed,frozen=frozen,repeats=repeats)
            x.update(backbone=bone,label=label,variant=variant,reference="Default Fixed-Basis TTT")
            out.append(x)
    return out

def mechanism_groups(records,repeats):
    rows=select(records,panel="observed_development",dataset="bedlam");out=[];direct=[]
    for bone in ["duomo","genmo"]:
        fixed=select(rows,backbone=bone,method="fixed",variant="default",N=2,K=3,training_budget=0,sampling_steps=50)
        off=select(rows,backbone=bone,method="fixed",variant="visible_off",N=2,K=3,training_budget=0,sampling_steps=50)
        frozen=report.frozen_rows(rows,dict(panel="observed_development",dataset="bedlam",backbone=bone))
        groups=[]
        if bone=="duomo":
            groups.append(("Meta + TTT (B=1024)",select(rows,backbone=bone,method="meta",variant="default",N=2,K=3,training_budget=1024,sampling_steps=50),list(EXPECTED_SEEDS),fixed,"D-Fixed","Hidden smooth / Visible Off"))
        else:
            for variant in ["M00","M10","M01","M11"]:
                enabled=variant in ["M10","M11"];ref=fixed if enabled else off
                q=select(rows,backbone=bone,method="meta",variant=variant,N=2,K=3,training_budget=128,sampling_steps=50)
                groups.append((f"Meta {variant} (B=128)",q,list(EXPECTED_SEEDS),ref,"G-Fixed-On" if enabled else "G-Fixed-Off",
                    ("Balanced" if variant in ["M01","M11"] else "Hidden")+" / Visible "+("On" if enabled else "Off")))
        budget=1024 if bone=="duomo" else 128
        groups.append((f"Static Residual (B={budget})",select(rows,backbone=bone,method="static",N=0,K=0,training_budget=budget,sampling_steps=50),
                       list(EXPECTED_SEEDS),fixed,"D-Fixed" if bone=="duomo" else "G-Fixed-On","Matched outer / No online update"))
        groups.append(("State Optimization (K=10)",select(rows,backbone=bone,method="state_optimization",N=0,K=10,training_budget=0,sampling_steps=50),
                       [0],fixed,"D-Fixed" if bone=="duomo" else "G-Fixed-On","Train-locked LR / No fast-weight update"))
        for label,q,seeds,ref,refname,objective in groups:
            x=row_summary(q,224,seeds,reference=ref,frozen=frozen,repeats=repeats)
            x.update(backbone=bone,label=label,matched_reference=refname,objective=objective,
                     actual_support_count=0 if label.startswith(("Static","State")) else 2,reference_N=2,reference_K=3,training_budget=q[0]["training_budget"] if q else None)
            out.append(x)
    for a,b,name in [("M01","M00","Outer balance, Visible Off"),("M11","M10","Outer balance, Visible On"),
                     ("M10","M00","Online Visible, Hidden outer"),("M11","M01","Online Visible, Balanced outer")]:
        q=select(rows,backbone="genmo",method="meta",variant=a,N=2,K=3,training_budget=128)
        ref=select(rows,backbone="genmo",method="meta",variant=b,N=2,K=3,training_budget=128)
        done=coverage(q,224,list(EXPECTED_SEEDS))["protocol_complete"] and coverage(ref,224,list(EXPECTED_SEEDS))["protocol_complete"]
        direct.append(dict(name=name,candidate=a,reference=b,status="Ready" if done else "Pending",
            paired={k:pair_stats(q,ref,k,repeats) if done else dict(mean=None,ci95=None) for k in [H,C,A]}))
    return out,direct

def real_streams(records,external):
    real=select(records,panel="known_camera_chunks",dataset="emdb")
    streams={}
    for bone in ["duomo","genmo"]:
        fixed=select(real,backbone=bone,method="fixed",variant="default",N=2,K=3,training_budget=0,sampling_steps=50)
        frozen=report.frozen_rows(real,dict(panel="known_camera_chunks",dataset="emdb",backbone=bone))
        streams[bone+"/Frozen"]=[dict(r,train_seed=0,method="frozen") for r in frozen]
        streams[bone+"/Fixed"]=[dict(r,train_seed=0) for r in fixed]
        for seed in EXPECTED_SEEDS:
            streams[f"{bone}/Meta{seed}"]=select(real,backbone=bone,method="meta",variant="default",N=2,K=3,
                                                training_budget=1024,sampling_steps=50,train_seed=seed)
    for name in ["wham","gvhmr","cycleadapt"]:
        streams[name+"/Native"]=[dict(r,train_seed=0,method="external") for r in external if r["backbone"]==name]
    return streams

def all_frames(rows):
    return {r["id"]:r for r in rows if r.get("framewise") and terminal(r)}

def common_real(streams):
    """Same positional frame set across all13; derivatives share finite owned centers."""
    lookup={name:all_frames(rows) for name,rows in streams.items()}
    all_ids=set.intersection(*(set(x) for x in lookup.values())) if all(lookup.values()) else set()
    transformed={name:[] for name in streams};masks={};totals=collections.Counter();pa_missing=collections.Counter();no_common=[]
    for ident in sorted(all_ids):
        entries=[lookup[name][ident] for name in streams]
        for binding_key in ["label_sha256","evaluator_sha256"]:
            known={row.get(binding_key) for row in entries if row.get(binding_key)}
            if len(known)>1:raise ValueError("Common-frame benchmark binding differs: "+binding_key)
        for name,row in zip(streams,entries):
            fw=row["framewise"]
            pa_missing[name]+=sum(report.numeric(a) and not report.numeric(b) for a,b in zip(fw["MVE_mm"],fw["PA_MPJPE_mm"]))
        lengths={len(r["framewise"].get("MVE_mm",[])) for r in entries}
        if len(lengths)!=1:raise ValueError("Real common-frame length mismatch")
        n=lengths.pop();position=np.ones(n,bool)
        for row in entries:
            for key in POSITION:
                vals=np.asarray([np.nan if x is None else x for x in row["framewise"][key]],float)
                if len(vals)!=n:raise ValueError("Position frame identity mismatch")
                position &= np.isfinite(vals)
        acceleration=position.copy()
        for row in entries:
            vals=np.asarray([np.nan if x is None else x for x in row["framewise"]["AccelerationError_m_s2"]],float)
            if len(vals)!=n:raise ValueError("Temporal frame centers were not aligned")
            acceleration &= np.isfinite(vals)
        if not position.any():no_common.append(ident);continue
        masks[ident]=dict(position_local_frames=np.flatnonzero(position).tolist(),
                          acceleration_local_centers=np.flatnonzero(acceleration).tolist())
        totals["position_frames"]+=int(position.sum());totals["acceleration_centers"]+=int(acceleration.sum())
        for name in streams:
            row=copy.deepcopy(lookup[name][ident]);row["metrics"]={};row["mask_counts"]={};row["error_sums"]={}
            for key in REAL_METRICS:
                domain=acceleration if key=="AccelerationError_m_s2" else position
                values=np.asarray([np.nan if x is None else x for x in row["framewise"][key]],float)
                row["metrics"][key]=float(values[domain].mean()) if domain.any() else None
                row["mask_counts"][key]=int(domain.sum());row["error_sums"][key]=float(values[domain].sum())
            transformed[name].append(row)
    return transformed,dict(common_conditions=len(masks),stream_count=len(streams),initial_condition_intersection=len(all_ids),no_common_position_conditions=no_common,PA_undefined_owned_frames_per_stream=dict(pa_missing),**totals,masks=masks,
        positions="Intersection of all13 streams and all three positional metrics",
        acceleration="Intersection of all13 finite world-space acceleration centers and common positional centers",
        framewise_not_PA_differentiated=True,native_metrics_retain_frames_removed_by_common_PA_intersection=True)

def merge_stream_group(streams,keys,method,seeded):
    result=[]
    for key in keys:
        for row in streams.get(key,[]):
            q=dict(row);q["method"]="meta" if seeded else method
            result.append(q)
    return result

def frameweighted(rows,seeds,metric):
    per={}
    for s in seeds:
        q=[r for r in rows if r["train_seed"]==s and report.numeric(r.get("mask_counts",{}).get(metric)) and r["mask_counts"][metric]>0 and report.numeric(r.get("error_sums",{}).get(metric))]
        counts=[r.get("mask_counts",{}).get(metric) for r in q]
        sums=[r.get("error_sums",{}).get(metric) for r in q]
        per[str(s)]=float(sum(sums)/sum(counts)) if q and all(report.numeric(x) for x in counts+sums) and sum(counts)>0 else None
    vals=list(per.values())
    return dict(mean=float(np.mean(vals)) if vals and all(report.numeric(v) for v in vals) else None,
        seed_sd=float(np.std(vals,ddof=1)) if len(vals)>1 and all(report.numeric(v) for v in vals) else 0. if len(vals)==1 and report.numeric(vals[0]) else None,
        per_seed=per,aggregation="Frame weighted common subset; three-seed Mean/SD for Meta")

def real_table(records,external,external_info,repeats):
    streams=real_streams(records,external)
    ready=len(streams)==13 and all(coverage(q,210,[q[0]["train_seed"]] if q else [0],"MVE_mm")["protocol_complete"] for q in streams.values())
    # A Meta single-seed stream still explicitly carries that seed for readiness.
    common,domain=common_real(streams) if ready else ({name:[] for name in streams},dict(common_conditions=0,stream_count=13,status="Pending all13 streams"))
    groups=[("WHAM",["wham/Native"],[0],None),("GVHMR",["gvhmr/Native"],[0],None),
            ("CycleAdapt",["cycleadapt/Native"],[0],None)]
    for bone in ["duomo","genmo"]:
        groups += [(bone+" — Frozen",[bone+"/Frozen"],[0],None),
                   (bone+" — Fixed-Basis TTT",[bone+"/Fixed"],[0],bone),
                   (bone+" — Meta + TTT",[f"{bone}/Meta{s}" for s in EXPECTED_SEEDS],list(EXPECTED_SEEDS),bone)]
    rows=[]
    for label,keys,seeds,bone in groups:
        seeded=len(seeds)>1
        native=merge_stream_group(streams,keys,"real",seeded)
        matched=merge_stream_group(common,keys,"real",seeded)
        cov=coverage(native,210,seeds,"MVE_mm")
        nstats={k:abs_stats(native,k) for k in REAL_METRICS}
        raw=dict(label=label,status="Ready" if ready else "Pending",coverage=cov,
            common_frameweighted={k:frameweighted(matched,seeds,k) for k in REAL_METRICS},
            native_source_or_subject_equal=nstats,native_frameweighted={k:frameweighted(native,seeds,k) for k in REAL_METRICS},
            native_common_case_ids={k:sorted(report.common_ids(native,k)) if native else [] for k in REAL_METRICS},
            native_frame_counts_per_seed={str(s):sum(r.get("mask_counts",{}).get("MVE_mm",0) for r in native if r["train_seed"]==s) for s in seeds})
        if bone:
            ref=merge_stream_group(streams,[bone+"/Frozen"],"real",False)
            cref=merge_stream_group(common,[bone+"/Frozen"],"real",False)
            raw["native_subject_equal_vs_frozen"]={k:pair_stats(native,ref,k,repeats) if cov["protocol_complete"] else dict(mean=None,ci95=None) for k in REAL_METRICS}
            raw["common_subject_equal_vs_frozen"]={k:pair_stats(matched,cref,k,repeats) if ready else dict(mean=None,ci95=None) for k in REAL_METRICS}
        rows.append(raw)
    return dict(status="Ready" if ready else "Pending",rows=rows,domain=domain,external_manifest=external_info,
        expected_streams=13,stream_status={name:coverage(q,210,[q[0]["train_seed"]] if q else [0],"MVE_mm") for name,q in streams.items()},
        track="EMDB1 known-camera120-frame custom chunks, SMPL6890/24joints; not official full-sequence benchmark",
        native_input_policy=str(OUT/"data/external_baselines/native_configuration_policy.json"),
        blocked_tracks=[dict(dataset=x,status="Pending",reason="No bound executable RGB/camera/body-label evaluation track") for x in ["RICH","EgoBody"]])

def number(summary,key="mean",sd=False,ready=True):
    if not ready:return "TBD"
    value=summary.get(key)
    if not report.numeric(value):return summary.get("value_status","NA")
    text=f"{value:.3f}"
    if sd and report.numeric(summary.get("seed_sd")):text+=f" ± {summary['seed_sd']:.3f}"
    return text

def delta(summary,ci=False,ready=True):
    text=number(summary,ready=ready)
    if ci and ready and summary.get("ci95") is not None:
        text+=f" [{summary['ci95'][0]:.3f}, {summary['ci95'][1]:.3f}]"
    return text

def count_text(row):
    c=row["coverage"]
    return f'{c["fallback_conditions_any_seed"]} / {c["NA_conditions_any_seed"]} ({c["evaluated_common_conditions"]}/{c["total_conditions"]})'

def emphasize(table,raw,start,stop,columns,directions,can_rank):
    if not can_rank:return
    for col,direction in zip(columns,directions):
        vals=[raw[i][col] for i in range(start,stop)]
        valid=[x for x in vals if report.numeric(x)]
        if len(valid)<2:continue
        best=min(valid) if direction=="min" else max(valid)
        for i,v in zip(range(start,stop),vals):
            if report.numeric(v) and np.isclose(v,best,atol=1e-10,rtol=0):table[i][col]="**"+table[i][col]+"**"

def markdown_table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]+
                     ["| "+" | ".join(map(str,row))+" |" for row in rows])

def markdown(data):
    parts=["# Paper quantitative table fragments","",
        "Generated from sealed expected records. TBD means pending protocol completion. Meta/Static require all three declared seeds. Bold marks extrema only within a complete comparable group.",
        "For multi-seed rows, Fallback/NA count conditions with any seed affected; raw JSON retains all seed-condition counts.",""]
    for panel,rows in data["table1"].items():
        table=[];values=[]
        for x in rows:
            done=x["status"]=="Ready";abs=x["absolute"];p=x.get("paired_frozen",{}).get(H,{})
            table.append([x["backbone"],x["label"]]+[number(abs[k],sd=len(x["coverage"]["expected_seeds"])>1,ready=done) for k in [H,C,A]]+
                         ["—" if x["label"]=="Frozen" else delta(p,True,done),
                          "—" if x["label"]=="Frozen" else (f'{p["source_or_subject_win_rate_pct"]:.1f}' if done and report.numeric(p.get("source_or_subject_win_rate_pct")) else "TBD"),
                          count_text(x)])
            values.append([None,None]+[abs[k].get("mean") for k in [H,C,A]]+[p.get("mean"),p.get("source_or_subject_win_rate_pct"),None])
        for first in [0,4]:
            ready=all(x["status"]=="Ready" for x in rows[first:first+4])
            # Same case sets per metric are required before ranking absolute rows.
            common=all(len({tuple(rows[i]["absolute"][k].get("common_ids",[])) for i in range(first,first+4)})==1 for k in [H,C,A])
            emphasize(table,values,first,first+4,[2,3,4],["min"]*3,ready and common)
        parts += [f"## Table 1 — {panel}","",markdown_table(
            ["Backbone","Method","PVE-H (Full, mm) ↓","PVE-Clear (Full, mm) ↓","PVE-All (Full, mm) ↓","ΔPVE-H vs Frozen (mm) ↑ [95% CI]","Source Win Rate (%) ↑","Fallback / NA (Evaluated / Total)"],table),""]
    t2=data["table2"];table=[];values=[]
    for x in t2["rows"]:
        done=t2["status"]=="Ready";d=x["common_frameweighted"];cov=x["coverage"]
        table.append([x["label"]]+[number(d[k],sd=len(cov["expected_seeds"])>1,ready=done) for k in REAL_METRICS]+
                     [f'{t2["domain"].get("common_conditions",0)}/210',f'{100*cov["failure_conditions_any_seed"]/210:.1f}' if cov["protocol_complete"] else "TBD"])
        values.append([None]+[d[k].get("mean") for k in REAL_METRICS]+[None,None])
    emphasize(table,values,0,len(table),[1,2,3,4],["min"]*4,t2["status"]=="Ready")
    parts += ["## Table 2 — EMDB1, common thirteen-stream frame subset","",
              markdown_table(["Method","MPJPE (mm) ↓","PA-MPJPE (mm) ↓","MVE (mm) ↓","Acceleration Error (m/s²) ↓","Evaluated / Total","Native Failure Rate (%) ↓"],table),"",
              f'Common conditions/frames: {t2["domain"].get("common_conditions",0)} / {t2["domain"].get("position_frames",0)}; Acceleration centers: {t2["domain"].get("acceleration_centers",0)}. Native coverage and subject-equal paired gains remain separate in JSON. RICH/EgoBody tracks remain Pending until resources/protocols bind.',""]
    table=[];values=[]
    for x in data["table3"]:
        done=x["status"]=="Ready";p=x["paired_reference"];f=x["paired_frozen"].get(H,{})
        table.append([x["backbone"],x["label"]]+[("—" if x["variant"]=="default" else delta(p[k],ready=done)) for k in [H,C,A]]+
                     [f'{f["degradation_gt5mm_pct"]:.1f}' if done and report.numeric(f.get("degradation_gt5mm_pct")) else "TBD",
                      f'{x["coverage"]["support_availability_pct"]:.1f}' if done else "TBD"])
        values.append([None,None]+[None if x["variant"]=="default" else p[k].get("mean") for k in [H,C,A]]+[f.get("degradation_gt5mm_pct"),x["coverage"]["support_availability_pct"]])
    for first,stop in [(0,4),(4,9)]:
        ready=all(x["status"]=="Ready" for x in data["table3"][first:stop])
        comparable=all(len({tuple(x["paired_reference"][k].get("common_ids",[])) for x in data["table3"][first:stop]})==1 for k in [H,C,A])
        emphasize(table,values,first,stop,[2,3,4,5,6],["max","max","max","min","max"],ready and comparable)
    parts += ["## Table 3 — Self-supervision and support","",markdown_table(
        ["Backbone","Fixed-Basis Variant","ΔPVE-H (mm) ↑","ΔPVE-Clear (mm) ↑","ΔPVE-All (mm) ↑","Deg. Rate vs Frozen (>5 mm, %) ↓","Support Availability (%) ↑"],table),""]
    table=[];values=[]
    for x in data["table4"]["rows"]:
        done=x["status"]=="Ready";p=x["paired_reference"];f=x["paired_frozen"].get(H,{})
        table.append([x["backbone"],x["label"],x["objective"],x["matched_reference"],
                     delta(p[H],True,done),delta(p[C],ready=done),delta(p[A],ready=done),
                     f'{f["degradation_gt5mm_pct"]:.1f}' if done and report.numeric(f.get("degradation_gt5mm_pct")) else "TBD"])
        values.append([None]*4+[p[k].get("mean") for k in [H,C,A]]+[f.get("degradation_gt5mm_pct")])
    # Only compare configurations with the same matched reference and learning budget.
    grouped=collections.defaultdict(list)
    for i,x in enumerate(data["table4"]["rows"]):
        grouped[(x["backbone"],x["matched_reference"],x["training_budget"])].append(i)
    for indices in grouped.values():
        if len(indices)<2 or not all(data["table4"]["rows"][i]["status"]=="Ready" for i in indices):continue
        for col,key in [(4,H),(5,C),(6,A)]:
            pairs=[data["table4"]["rows"][i]["paired_reference"][key] for i in indices]
            if len({tuple(x.get("common_ids",[])) for x in pairs})!=1:continue
            vals=[x.get("mean") for x in pairs]
            if all(report.numeric(v) for v in vals):
                best=max(vals)
                for i,v in zip(indices,vals):
                    if np.isclose(v,best,atol=1e-10,rtol=0):table[i][col]="**"+table[i][col]+"**"
    parts += ["## Table 4 — Learning and test-time updates","",markdown_table(
        ["Backbone","Configuration","Outer / Online","Matched Reference","ΔPVE-H (mm) ↑ [95% CI]","ΔPVE-Clear (mm) ↑","ΔPVE-All (mm) ↑","Deg. Rate vs Frozen (>5 mm, %) ↓"],table),"",
        "DuoMo Meta/Static use B=1024; GENMO factorial/Static use B=128. Static and State have actual N=0 and matched reference N=2,K=3. Formal GENMO1024 is reported in Table1, separate from M11_128.",""]
    return "\n".join(parts)

def main():
    p=argparse.ArgumentParser();p.add_argument("--records",type=Path,default=OUT/"expected_all_records.jsonl")
    p.add_argument("--external",type=Path,default=OUT/"external_baselines/score_manifest.json")
    p.add_argument("--output",type=Path,default=OUT/"report/tables");p.add_argument("--bootstrap",type=int,default=10000);args=p.parse_args()
    started=time.monotonic();records=load_main(args.records);external,extinfo=load_external(args.external)
    table1={panel:controlled_groups(records,panel,total,args.bootstrap) for panel,total in
            [("observed_development",224),("independent_7source",84)]}
    table3=ablation_groups(records,args.bootstrap);table4,direct=mechanism_groups(records,args.bootstrap)
    table2=real_table(records,external,extinfo,args.bootstrap)
    data=dict(schema="paper_table_statistics_v1",bootstrap_repeats=args.bootstrap,source_sha256=metrics.sha(__file__),
        report_source_sha256=metrics.sha(report.__file__),metric_source_sha256=metrics.sha(metrics.__file__),
        expected_records_sha256=metrics.sha(args.records),record_count=len(records),external_count=len(external),
        table1=table1,table2=table2,table3=table3,table4=dict(rows=table4,factorial_direct_comparisons=direct),
        predictions_selected_by_metrics=False,missing_seeds_never_filled=True,
        group_ci_and_seed_sd_are_distinct=True,
        cost_policy=dict(advantages_not_claimed=True,
            online_receipt_seconds="Full K10 multi-milestone trajectory, potentially co-resident; not formal K3 latency",
            trace_seconds="Support forward/backward only",
            sidecar_seconds="Generation plus body conversion plus NPZ IO; these components are not separately measurable here",
            zero_seconds_shared_Frozen="Cache hardlink hit, not free sampling",
            frontend="Support RGB remasking/feature extraction is separate preparation cost",
            shared_GPU_wall_time="Concurrent cost, never dedicated-device latency or end-to-end latency"),
        seconds=time.monotonic()-started)
    args.output.mkdir(parents=True,exist_ok=True)
    metrics.write(args.output/"tables.json",data)
    (args.output/"table_fragments.txt").write_text(markdown(data)+"\n")
    metrics.write(args.output/"table2_common_frame_mask.json",table2["domain"])
    with (args.output/"table_case_metrics.csv").open("w",newline="") as file:
        fields=["panel","dataset","backbone","method","variant","training_budget","N","K","train_seed","id","source_group","subject","status","prediction_status","prediction_sha256",H,C,A]+list(REAL_METRICS)
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for row in records+external:
            writer.writerow({k:row.get("metrics",{}).get(k) if k in [H,C,A]+list(REAL_METRICS) else row.get(k) for k in fields})
    print("PAPER_TABLES",str(args.output),len(records),len(external),"seconds",data["seconds"],flush=True)
if __name__=="__main__":main()
