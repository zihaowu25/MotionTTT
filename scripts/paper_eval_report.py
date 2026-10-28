"""Grouped paper statistics and compact scientific figures from sealed score records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
import numpy as np
from motionttt.evaluation.paper_protocol import PROTOCOL, read, write, sha

GROUP_FIELDS = ("panel", "dataset", "backbone", "method", "variant", "N", "K",
                "training_budget", "sampling_steps")
BOOTSTRAP_SEED = 20261029
MAIN_K = (0, 1, 3, 5, 10)


def normalize(record):
    r = dict(record)
    cfg = r.get("config", {})
    for k in GROUP_FIELDS+("train_seed", "visible_weight", "support_available", "support_loss",
                           "loss_state", "published_weight_state", "actual_updates", "reference_K", "reference_N"):
        if r.get(k) is None and cfg.get(k) is not None:
            r[k] = cfg[k]
    r["K"] = int(r.get("K", r.get("step", 0)))
    r["variant"] = r.get("variant") or "default"
    r["N"] = int(2 if r.get("N") is None else r["N"])
    r["sampling_steps"] = int(r.get("sampling_steps") or 50)
    r["training_budget"] = int(r.get("training_budget") or 0)
    r["train_seed"] = int(r.get("train_seed") or 0)
    r["panel"] = r.get("panel") or r.get("dataset")
    r["metrics"] = r.get("metrics") or {}
    r["id"] = str(r.get("id", r.get("case")))
    r["method"] = str(r.get("method", r.get("basis_type", "unknown"))).lower()
    return r


def descriptor(r):
    return {k: r.get(k) for k in GROUP_FIELDS}


def group_id(r):
    return hashlib.sha256(json.dumps(descriptor(r), sort_keys=True).encode()).hexdigest()[:16]


def seed_set(rows):
    return (11, 29, 47) if rows[0]["method"] in {"meta", "static"} else tuple(
        sorted({r["train_seed"] for r in rows}))


def source_of(r):
    if str(r["dataset"]).lower() == "bedlam":
        return str(r.get("source_group") or r.get("subject") or r["id"])
    return str(r.get("subject") or r.get("source_group") or r["id"])


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def finite_rows(rows, metric, seed):
    return {r["id"]: r for r in rows if r["train_seed"] == seed and numeric(r["metrics"].get(metric))}


def common_ids(rows, metric):
    seeds = seed_set(rows)
    sets = [set(finite_rows(rows, metric, s)) for s in seeds]
    return set.intersection(*sets) if sets else set()


def group_mean(values):
    grouped = defaultdict(list)
    for source, value in values:
        grouped[source].append(float(value))
    return {s: float(np.mean(v)) for s, v in grouped.items()}


def absolute(rows, metric):
    seeds = seed_set(rows)
    common = common_ids(rows, metric)
    per_seed, sources, weighted = {}, {}, {}
    for seed in seeds:
        active = [r for r in rows if r["train_seed"] == seed and r["id"] in common]
        gm = group_mean((source_of(r), r["metrics"][metric]) for r in active)
        sources[str(seed)] = gm
        per_seed[str(seed)] = float(np.mean(list(gm.values()))) if gm else None
        sums = [r.get("error_sums", {}).get(metric) for r in active]
        counts = [r.get("mask_counts", {}).get(metric) for r in active]
        weighted[str(seed)] = (float(sum(sums)/sum(counts)) if active and all(
            numeric(v) for v in sums+counts) and sum(counts) > 0 else None)
    vals = [v for v in per_seed.values() if v is not None]
    return dict(mean=float(np.mean(vals)) if len(vals) == len(seeds) and vals else None,
                seed_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 if vals else None,
                per_seed=per_seed, group_means=sources, frame_or_point_weighted_per_seed=weighted,
                common_evaluated_conditions=len(common), expected_seeds=list(seeds),
                present_seeds=sorted({r["train_seed"] for r in rows}))


def paired_values(rows, reference, metric):
    seeds = seed_set(rows)
    reference_seeds = seed_set(reference)
    candidates, refs, ids = {}, {}, []
    for seed in seeds:
        candidates[seed] = finite_rows(rows, metric, seed)
        rs = seed if seed in reference_seeds else reference_seeds[0] if len(reference_seeds) == 1 else None
        refs[seed] = finite_rows(reference, metric, rs) if rs is not None else {}
        ids.append(set(candidates[seed]) & set(refs[seed]))
    common = set.intersection(*ids) if ids else set()
    values = []
    for seed in seeds:
        subset = []
        for ident in sorted(common):
            r, q = candidates[seed][ident], refs[seed][ident]
            if source_of(r) != source_of(q):
                raise ValueError("Paired source identity mismatch")
            subset.append((r, float(q["metrics"][metric]-r["metrics"][metric])))
        groups = defaultdict(list)
        for r, d in subset:
            groups[source_of(r)].append((r, d))
        for source, group in groups.items():
            weight = 1/len(seeds)/len(groups)/len(group)
            for r, d in group:
                values.append(dict(id=r["id"], source=source, seed=seed, delta=d, weight=weight))
    return values, common


def bootstrap_groups(values, repeats=10000):
    values = np.asarray(values, np.float64)
    if not len(values):
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = np.empty(repeats)
    for first in range(0, repeats, 512):
        n = min(512, repeats-first)
        sampled[first:first+n] = values[rng.integers(len(values), size=(n, len(values)))].mean(1)
    return np.percentile(sampled, [2.5, 97.5]).tolist()


def paired(rows, reference, metric, repeats=10000):
    values, common = paired_values(rows, reference, metric)
    per_seed_source = defaultdict(dict)
    for seed in seed_set(rows):
        per_seed_source[seed] = group_mean((v["source"], v["delta"]) for v in values if v["seed"] == seed)
    sources = sorted({v["source"] for v in values})
    source_values = [np.mean([per_seed_source[s][g] for s in seed_set(rows)]) for g in sources]
    return dict(mean=float(np.mean(source_values)) if source_values else None,
                ci95=bootstrap_groups(source_values, repeats),
                source_or_subject_win_rate_pct=float(100*np.mean(np.asarray(source_values) > 1e-6)) if sources else None,
                degradation_gt5mm_pct=float(100*sum(v["weight"] for v in values if v["delta"] < -5)) if values else None,
                evaluated_conditions=len(common), groups=len(sources), per_source=dict(zip(sources, map(float, source_values))),
                per_seed={str(s): float(np.mean(list(g.values()))) if g else None for s, g in per_seed_source.items()},
                worst_conditions=sorted(values, key=lambda v: v["delta"])[:8])


def frozen_rows(records, target):
    # Derive a single zero-weight reference; extra sampling/static are never Frozen.
    allowed = [r for r in records if r["panel"] == target["panel"] and r["dataset"] == target["dataset"] and
               r["backbone"] == target["backbone"] and r["sampling_steps"] == 50 and r["K"] == 0 and
               (r["method"] == "frozen" or (r["method"] == "fixed" and r["variant"] == "default"))]
    picked = {}
    for r in sorted(allowed, key=lambda r: (r["N"] != 2, r["train_seed"], r["id"])):
        if r["id"] not in picked:
            v = dict(r);v["method"] = "frozen";v["train_seed"] = 0;picked[r["id"]] = v
        else:
            other = picked[r["id"]]
            for metric in set(other["metrics"]) & set(r["metrics"]):
                a,b=other["metrics"][metric],r["metrics"][metric]
                if numeric(a) and numeric(b) and not np.isclose(a,b,atol=1e-5,rtol=0):
                    raise ValueError("Zero-state reference differs across support counts")
    return list(picked.values())


def fixed_reference(records, target, matched=False):
    reference_step = target.get("reference_K")
    reference_step = target["K"] if reference_step is None else int(reference_step)
    reference_count = target.get("reference_N")
    reference_count = target["N"] if reference_count is None else int(reference_count)
    variant = "default"
    if matched and target["backbone"] == "genmo" and target.get("visible_weight") == 0:
        variant = "visible_off"
    if matched:
        variant = target.get("reference_variant") or variant
    return [r for r in records if r["panel"] == target["panel"] and r["dataset"] == target["dataset"] and
            r["backbone"] == target["backbone"] and r["method"] == "fixed" and r["variant"] == variant and
            r["N"] == reference_count and r["K"] == reference_step and r["sampling_steps"] == 50]


def load_records(folder=None, manifest=None):
    if manifest:
        raw = Path(manifest).read_text()
        rows = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
        records = []
        for item in rows:
            if isinstance(item, str):
                records.append(read(item))
            elif "metrics" in item:
                records.append(item)
            else:
                path = item.get("score_path", item.get("output"))
                r = dict(item)
                case_path = item.get("case_json")
                if case_path and Path(case_path).exists():
                    c = read(case_path)
                    r.update({k: c.get(k) for k in ["id", "dataset", "source_group", "subject", "part", "panel"]})
                prediction = item.get("prediction")
                if prediction and Path(prediction).with_suffix(".json").exists():
                    receipt = read(Path(prediction).with_suffix(".json"))
                    r.update(receipt)
                if path and Path(path).exists():
                    r.update(read(path))
                else:
                    r["status"] = item.get("status", "pending");r["metrics"] = {}
                records.append(r)
    else:
        records = []
        for path in sorted(Path(folder).rglob("*.json")):
            r = read(path)
            if r.get("schema_version") == PROTOCOL["schema"] and ("metrics" in r or "status" in r):
                records.append(r)
    return [normalize(r) for r in records]


def aggregate(records, repeats=10000):
    grouped = defaultdict(list)
    for r in records:
        grouped[group_id(r)].append(r)
    summaries = []
    for gid, rows in sorted(grouped.items()):
        seen = set()
        for r in rows:
            identity = (r["id"], r["train_seed"])
            if identity in seen:
                raise ValueError("Duplicate case/seed in configuration "+gid)
            seen.add(identity)
        row = {**descriptor(rows[0]), "group_id": gid}
        row.update(total_conditions=len({r["id"] for r in rows}), total_records=len(rows),
                   fallback_records=sum(r.get("prediction_status") in {"fallback", "frozen_fallback", "verified_frozen_fallback"} or bool(r.get("fallback_reason")) for r in rows),
                   failure_records=sum(r.get("status") not in {"ready", "complete"} for r in rows),
                   support_available_pct=100*np.mean([all(q.get("support_available") is True for q in rows if q["id"] == ident)
                                                     for ident in sorted({r["id"] for r in rows})]))
        metric_names=sorted({k for r in rows for k in r["metrics"]})
        row["metrics"]={m:absolute(rows,m) for m in metric_names}
        row["metric_NA_records"]={m:sum(not numeric(r["metrics"].get(m)) for r in rows) for m in metric_names}
        frozen=frozen_rows(records,rows[0])
        default=fixed_reference(records,rows[0])
        matched=fixed_reference(records,rows[0],matched=True)
        for name,ref in [("vs_frozen",frozen),("vs_default_fixed",default),("vs_matched_fixed",matched)]:
            row[name]={m:paired(rows,ref,m,repeats) for m in metric_names if ref and any(numeric(r["metrics"].get(m)) for r in rows)}
        summaries.append(row)
    direct=[]
    for gid,rows in grouped.items():
        a=rows[0]
        if a["method"]!="meta" or a["training_budget"]!=128 or a["K"]!=3:
            continue
        for before,after in [("M00","M01"),("M10","M11"),("M00","M10"),("M01","M11")]:
            if a["variant"]!=after:continue
            ref=[r for r in records if all(r.get(k)==a.get(k) for k in ["panel","dataset","backbone","N","K","training_budget","sampling_steps","method"]) and r["variant"]==before]
            if ref:
                direct.append(dict(reference=before,candidate=after,configuration=descriptor(a),
                                   metrics={m:paired(rows,ref,m,repeats) for m in ["PVE_H_Full_mm","PVE_Clear_Full_mm","PVE_All_Full_mm"]}))
    return dict(schema="paper_grouped_statistics_v1",bootstrap_repeats=repeats,bootstrap_seed=BOOTSTRAP_SEED,
                aggregation="condition mean -> source/subject equal -> training-seed equal",
                pending_records=sum(r.get("status")=="pending" for r in records),
                evaluation_failure_records=sum(r.get("status")=="evaluation_failure" for r in records),
                seed_sd_ddof=1,win_tolerance_mm=1e-6,records=len(records),groups=summaries,direct_meta_contrasts=direct)


def write_csv(path, rows, fields=None):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields=sorted({k for row in rows for k in row})
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def raw_rows(records):
    result=[]
    for r in records:
        q={k:r.get(k) for k in GROUP_FIELDS+("train_seed","id","case","source_group","subject","status","prediction_status",
                                           "support_available","support_loss","loss_state","published_weight_state","reference_K","reference_N","prediction_sha256")}
        q.update(r["metrics"]);result.append(q)
    return result


def curve_groups(records, backbone, panel, method, k):
    budget=1024 if method=="meta" else 0
    return [r for r in records if r["panel"]==panel and r["dataset"]=="bedlam" and r["backbone"]==backbone and
            r["method"]==method and r["variant"]=="default" and r["N"]==2 and r["K"]==k and
            r["sampling_steps"]==50 and r["training_budget"]==budget]


def normalized_loss_summary(rows, initial, repeats):
    converted, baseline=[],[]
    for r in rows:
        q=dict(r);q["metrics"]={}
        ref=next((v for v in initial if v["id"]==r["id"] and v["train_seed"]==r["train_seed"]),None)
        if (ref and numeric(r.get("support_loss")) and numeric(ref.get("support_loss")) and ref["support_loss"]>1e-8 and
            r.get("loss_state")==r.get("published_weight_state") and ref.get("loss_state")==0):
            q["metrics"]["normalized_loss"]=r["support_loss"]/ref["support_loss"]
        converted.append(q)
    if not converted:return dict(mean=None,ci95=None,evaluated_conditions=0)
    ab=absolute(converted,"normalized_loss")
    seeds=seed_set(converted)
    sources=sorted(set.intersection(*[set(ab["group_means"].get(str(s),{})) for s in seeds]))
    vals=[np.mean([ab["group_means"][str(s)][g] for s in seeds]) for g in sources]
    return dict(mean=ab["mean"],ci95=bootstrap_groups(vals,repeats),evaluated_conditions=ab["common_evaluated_conditions"])


def curve_data(records, backbone, panel, repeats):
    result=[]
    for method in ["fixed","meta"]:
        initial=curve_groups(records,backbone,panel,method,0)
        if not initial or (method=="meta" and set(r["train_seed"] for r in initial)!={11,29,47}):
            raise ValueError("Curve requires Fixed and all three formal Meta seeds at K0")
        for k in MAIN_K:
            rows=curve_groups(records,backbone,panel,method,k)
            if not rows:raise ValueError(f"Missing {backbone} {method} K{k} curve records")
            frozen=frozen_rows(records,rows[0])
            loss=normalized_loss_summary(rows,initial,repeats)
            h=paired(rows,frozen,"PVE_H_Full_mm",repeats)
            c=paired(rows,frozen,"PVE_Clear_Full_mm",repeats)
            result.append(dict(backbone=backbone,panel=panel,method=method,K=k,
                               support_loss_ratio=loss,hidden=h,clear=c))
    return result


def plot_curves(records, output, panel, backbone, repeats=10000):
    # PDF generation is explicitly requested by the parent only after its artifact marker.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data=curve_data(records,backbone,panel,repeats)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"legend.fontsize":8,
                         "pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":200})
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.0),layout="constrained")
    palette={"fixed":"#4477AA","meta":"#EE7733"}
    labels={"fixed":"Fixed-Basis TTT","meta":"Meta + TTT"}
    limits=[]
    for method in ["fixed","meta"]:
        d=[x for x in data if x["method"]==method]
        for ax,key,field in [(axs[0,0],"support_loss_ratio","mean"),(axs[0,1],"hidden","mean"),(axs[1,0],"clear","mean")]:
            means=[v[key][field] for v in d];cis=[v[key].get("ci95") for v in d]
            ax.plot(MAIN_K,means,marker="o",markersize=3,color=palette[method],label=labels[method])
            lo=np.array([c[0] if c else np.nan for c in cis]);hi=np.array([c[1] if c else np.nan for c in cis])
            ax.fill_between(MAIN_K,lo,hi,color=palette[method],alpha=.14,linewidth=0)
            if key in ["hidden","clear"]:limits.extend(lo[np.isfinite(lo)].tolist()+hi[np.isfinite(hi)].tolist())
        rows=curve_groups(records,backbone,panel,method,3)
        dist,_=paired_values(rows,frozen_rows(records,rows[0]),"PVE_H_Full_mm")
        x=np.array([v["delta"] for v in dist]);w=np.array([v["weight"] for v in dist])
        order=np.argsort(x,kind="stable");xx=x[order];yy=np.cumsum(w[order])
        axs[1,1].step(xx,yy,where="post",color=palette[method],label=labels[method])
        harm=100*w[x < -5].sum()
        axs[1,1].plot([],[],color=palette[method],label=f"{labels[method]}: {harm:.1f}% >5 mm degradation")
        write_csv(out/f"{backbone}_benefit_harm_{method}.csv",dist)
    for ax,title in zip(axs.flat,["(a) Support Fitting","(b) Hidden-region Correction","(c) Clear-region Impact","(d) Benefit-Harm Distribution"]):
        ax.set_title(title,loc="left");ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
    for ax in [axs[0,0],axs[0,1],axs[1,0]]:
        ax.set_xlabel("Online Updates, K");ax.set_xticks(MAIN_K);ax.axvline(3,color=".5",ls=":",lw=.8)
    axs[0,0].set_ylabel("Normalized Support Objective");axs[0,0].axhline(1,color=".6",lw=.7)
    axs[0,1].set_ylabel("Hidden-region PVE Reduction (mm)")
    axs[1,0].set_ylabel("Clear-region PVE Reduction (mm)")
    for ax in [axs[0,1],axs[1,0]]:ax.axhline(0,color=".3",lw=.8)
    if limits:
        lo,hi=min(0,min(limits)),max(0,max(limits));pad=max(.1,(hi-lo)*.1)
        axs[0,1].set_ylim(lo-pad,hi+pad);axs[1,0].set_ylim(lo-pad,hi+pad)
    axs[1,1].set_xlabel("Hidden-region PVE Reduction (mm)")
    axs[1,1].set_ylabel("Source-weighted Cumulative Probability")
    axs[1,1].axvline(0,color=".3",lw=.8);axs[1,1].axvline(-5,color=".5",ls="--",lw=.8)
    axs[1,1].set_ylim(0,1)
    axs[0,0].legend(frameon=False)
    # The ECDF legend reports actual weighted tail rates without extra panels.
    handles,labs=axs[1,1].get_legend_handles_labels();axs[1,1].legend(handles[1::2],labs[1::2],frameon=False,fontsize=6.5,loc="lower right")
    for ext in ["pdf","png"]:fig.savefig(out/f"{backbone}_update_analysis.{ext}",bbox_inches="tight")
    plt.close(fig)
    write(out/f"{backbone}_curve_statistics.json",dict(panel=panel,backbone=backbone,records=data,K_train=3,
          normalized_loss_minimum=1e-8,final_ecdf_K=3,zero_means_frozen_reference=True))
    flattened=[]
    for row in data:
        q={k:row[k] for k in ["backbone","panel","method","K"]}
        for what in ["support_loss_ratio","hidden","clear"]:
            q[what]=row[what]["mean"];ci=row[what].get("ci95")
            q[what+"_ci_low"]=ci[0] if ci else None;q[what+"_ci_high"]=ci[1] if ci else None
            q[what+"_conditions"]=row[what].get("evaluated_conditions")
        flattened.append(q)
    write_csv(out/f"{backbone}_curve_statistics.csv",flattened)
    return data


def plot_seed_curves(records, output, panel, backbone, repeats=10000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.6),layout="constrained")
    palette={11:"#4477AA",29:"#EE7733",47:"#228833"}
    csv_rows=[]
    for seed in [11,29,47]:
        for ax,metric,title in zip(axs,["PVE_H_Full_mm","PVE_Clear_Full_mm"],["Hidden-region Correction","Clear-region Impact"]):
            means=[]
            for k in MAIN_K:
                rs=[dict(r,method="meta_seed") for r in curve_groups(records,backbone,panel,"meta",k) if r["train_seed"]==seed]
                if not rs:raise ValueError("Missing per-seed curve state")
                v=paired(rs,frozen_rows(records,rs[0]),metric,repeats)
                means.append(v["mean"]);csv_rows.append(dict(backbone=backbone,seed=seed,K=k,metric=metric,**{k:v[k] for k in ["mean","evaluated_conditions","groups"]}))
            ax.plot(MAIN_K,means,marker="o",markersize=3,color=palette[seed],label=f"Meta seed {seed}")
            ax.set_title(title,loc="left");ax.set_xlabel("Online Updates, K");ax.set_ylabel("PVE Reduction (mm)")
            ax.set_xticks(MAIN_K);ax.axhline(0,color=".4",lw=.8);ax.axvline(3,color=".6",ls=":",lw=.8)
            ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
    axs[0].legend(frameon=False,fontsize=7)
    for ext in ["pdf","png"]:fig.savefig(out/f"{backbone}_seed_curves.{ext}",bbox_inches="tight")
    plt.close(fig);write_csv(out/f"{backbone}_seed_curves.csv",csv_rows)


def support_rows(records, backbone, panel, method, n, k):
    return [r for r in records if r["panel"]==panel and r["dataset"]=="bedlam" and r["backbone"]==backbone and
            r["method"]==method and r["variant"]=="default" and r["N"]==n and r["K"]==k and r["sampling_steps"]==50 and
            r["training_budget"]==(1024 if method=="meta" else 0)]


def plot_support_curves(records, output, panel, backbone, repeats=10000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    definitions=[("Fixed K=3",[(1,3),(2,3),(4,3)]),("Matched Support Evaluations",[(1,12),(2,6),(4,3)])]
    prepared={}
    common_sets=[]
    for mode,pairs in definitions:
        for method in ["fixed","meta"]:
            for n,k in pairs:
                key=(mode,method,n,k)
                rows=support_rows(records,backbone,panel,method,n,k)
                if not rows:raise ValueError(f"Missing support-count configuration {key}")
                if method=="meta" and {r["train_seed"] for r in rows}!={11,29,47}:raise ValueError("Support curves need three Meta seeds")
                prepared[key]=rows
                good=[r for r in rows if r.get("support_available") is True]
                common_sets.append(common_ids(good,"PVE_H_Full_mm") if good else set())
    common=set.intersection(*common_sets)
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.7),layout="constrained")
    csv_rows=[]
    palette={"fixed":"#4477AA","meta":"#EE7733"}
    for ax,(mode,pairs) in zip(axs,definitions):
        for method in ["fixed","meta"]:
            means=[];cis=[]
            for n,k in pairs:
                rows=prepared[(mode,method,n,k)]
                strict=[r for r in rows if r["id"] in common]
                frozen=frozen_rows(records,rows[0])
                result=paired(strict,frozen,"PVE_H_Full_mm",repeats) if strict else dict(mean=None,ci95=None,evaluated_conditions=0)
                operational=paired(rows,frozen,"PVE_H_Full_mm",repeats)
                ids=sorted({r["id"] for r in rows})
                available=100*np.mean([all(r.get("support_available") is True for r in rows if r["id"]==ident) for ident in ids])
                means.append(result["mean"]);cis.append(result["ci95"])
                csv_rows.append(dict(backbone=backbone,panel=panel,mode=mode,method=method,N=n,K=k,
                    mean=result["mean"],ci_low=result["ci95"][0] if result["ci95"] else None,
                    ci_high=result["ci95"][1] if result["ci95"] else None,common_conditions=len(common),
                    full_panel_conditions=len(ids),support_available_pct=available,
                    operational_fallback_gain=operational["mean"],operational_evaluated=operational["evaluated_conditions"]))
            ns=[n for n,k in pairs]
            ax.plot(ns,means,marker="o",markersize=3,color=palette[method],label="Fixed-Basis TTT" if method=="fixed" else "Meta + TTT")
            lo=[c[0] if c else np.nan for c in cis];hi=[c[1] if c else np.nan for c in cis]
            ax.fill_between(ns,lo,hi,color=palette[method],alpha=.14,linewidth=0)
            if method=="meta":
                for n,k,y,row in zip(ns,[k for n,k in pairs],means,csv_rows[-len(pairs):]):
                    if y is not None:ax.annotate(f"{row['support_available_pct']:.0f}% available", (n,y),xytext=(0,6),textcoords="offset points",ha="center",fontsize=6)
        ax.set_title(mode,loc="left");ax.set_xlabel("Number of Support Tasks, N")
        ax.set_ylabel("Hidden-region PVE Reduction (mm)");ax.set_xticks([1,2,4])
        ax.axhline(0,color=".4",lw=.8);ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
        if not common:ax.text(.5,.5,"NA: no common available cases",ha="center",transform=ax.transAxes)
    axs[0].legend(frameon=False,fontsize=7)
    fig.suptitle(f"{backbone.upper()}: {len(common)} common conditions; matched count is not matched time",fontsize=8)
    for ext in ["pdf","png"]:fig.savefig(out/f"{backbone}_support_analysis.{ext}",bbox_inches="tight")
    plt.close(fig);write_csv(out/f"{backbone}_support_statistics.csv",csv_rows)
    write(out/f"{backbone}_support_statistics.json",dict(common_conditions=sorted(common),records=csv_rows,matched_budget=12))



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores-root",type=Path)
    p.add_argument("--records",type=Path,help="JSON/JSONL score records or score paths")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--plot",action="store_true",help="Generate PDFs only after artifact authoring marker")
    p.add_argument("--panel")
    p.add_argument("--plot-seeds",action="store_true")
    p.add_argument("--plot-support",action="store_true")
    p.add_argument("--backbone",choices=["duomo","genmo","both"],default="both")
    args=p.parse_args()
    if not args.records and not args.scores_root:p.error("Supply --records or --scores-root")
    records=load_records(args.scores_root,args.records)
    if not records:raise ValueError("No scored paper records")
    args.output.mkdir(parents=True,exist_ok=True)
    report=aggregate(records,args.bootstrap)
    report["reporter_sha256"]=sha(__file__);report["metric_module_sha256"]=sha(ROOT/"motionttt/evaluation/paper_protocol.py")
    report["expected_records_manifest"]=str(args.records) if args.records else None
    report["expected_records_manifest_sha256"]=sha(args.records) if args.records else None
    report["coverage_denominator_verified_by_manifest"]=args.records is not None
    write(args.output/"grouped_statistics.json",report);write_csv(args.output/"case_metrics.csv",raw_rows(records))
    if args.plot or args.plot_seeds or args.plot_support:
        if not args.panel:p.error("Plot generation requires explicit --panel")
        for b in ["duomo","genmo"] if args.backbone=="both" else [args.backbone]:
            if args.plot:plot_curves(records,args.output/"plots",args.panel,b,args.bootstrap)
            if args.plot_seeds:plot_seed_curves(records,args.output/"plots",args.panel,b,args.bootstrap)
            if args.plot_support:plot_support_curves(records,args.output/"plots",args.panel,b,args.bootstrap)
    print(json.dumps(dict(records=len(records),groups=len(report["groups"]),output=str(args.output))))


if __name__=="__main__":
    main()

