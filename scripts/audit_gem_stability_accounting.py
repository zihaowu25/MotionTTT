"""Derive coverage and legacy fallback counts from actual inference receipts."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import gem_stability_confirmation as exp

def main():
    p=exp.bound_plan();s=exp.read(exp.OUT/'summary.json');rec=s['paired_records'];ids=s['valid_ids'];groups={}
    for i in ids:groups.setdefault(rec[i]['G0']['source'],[]).append(i)
    coverage={};status={}
    for name in s['results']:
        change=np.array([rec[i]['G0']['metrics']['pve_h_mm']-rec[i][name]['metrics']['pve_h_mm'] for i in ids])
        source=np.array([np.mean([rec[i]['G0']['metrics']['pve_h_mm']-rec[i][name]['metrics']['pve_h_mm'] for i in group]) for _,group in sorted(groups.items())])
        coverage[name]=dict(condition_median_gain_mm=float(np.median(change)),source_median_gain_mm=float(np.median(source)),condition_quartile_gain_mm=np.percentile(change,[25,75]).tolist(),threshold_wins={str(t):dict(conditions=int((change>t).sum()),sources=int((source>t).sum())) for t in [.001,.1,.5,1.,2.,5.]})
        rows=[]
        for ident in p['evaluation_ids']:
            if name in ['G0','old_fixed']:
                method='g0' if name=='G0' else 'fixed_k3'
                path=exp.rt.OUT/'predictions'/method/ident/'receipt.json'
            else:path=exp.OUT/'inference'/name/(ident+'.json')
            r=exp.read(path)
            state=r['status'];fb=r.get('fallback',r.get('fallback_reason'))
            rows.append(dict(id=ident,status=state,fallback=state=='fallback' or fb is not None,receipt_sha=exp.rt.sha(path),common=ident in ids))
        status[name]=dict(total=len(rows),common=len(ids),fallbacks_all=sum(r['fallback'] for r in rows),fallbacks_common=sum(r['fallback'] for r in rows if r['common']),status_counts={k:sum(r['status']==k for r in rows) for k in sorted({r['status'] for r in rows})},receipts=rows)
    common=dict(plan_sha=exp.rt.sha(exp.OUT/'plan.json'),summary_sha=exp.rt.sha(exp.OUT/'summary.json'),conditions=len(ids),sources=len(groups))
    exp.rt.write(exp.OUT/'analysis/improvement_coverage.json',dict(**common,methods=coverage))
    exp.rt.write(exp.OUT/'analysis/status_accounting.json',dict(**common,methods=status,note='Legacy evaluation omits fallback_reason. Count fallbacks from prediction receipts; raw summary legacy count is not authoritative. Metrics unchanged.'))
    original={i:exp.read(exp.rt.OUT/'evaluation/direct_k3'/(i+'.json')) for i in ids}
    context={};rng=np.random.default_rng(20261024)
    for metric in ['pve_h_mm','pve_clear_mm','pve_all_mm']:
        values=np.array([np.mean([original[i]['metrics']['full_'+metric] for i in g]) for _,g in sorted(groups.items())])
        change=np.array([original[i]['metrics']['full_'+metric]-rec[i]['G0']['metrics'][metric] for i in ids])
        detail=dict(source_equal_mean=float(values.mean()),degradation_gt5=int((change>5).sum()),p95_degradation=float(np.percentile(change,95)),worst_degradation=float(change.max()))
        for name in exp.CONFIGS:
            gain=np.array([np.mean([original[i]['metrics']['full_'+metric]-rec[i][name]['metrics'][metric] for i in g]) for _,g in sorted(groups.items())])
            boot=gain[rng.integers(len(gain),size=(10000,len(gain)))].mean(1)
            detail[name]=dict(gain=float(gain.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),source_wins=int((gain>.001).sum()))
        context[metric]=detail
    exp.rt.write(exp.OUT/'analysis/direct2d_context.json',dict(**common,metrics=context,receipts={i:exp.rt.sha(exp.rt.OUT/'evaluation/direct_k3'/(i+'.json')) for i in ids},note='Historical same-input Direct2D with its own train-calibrated LR0.01 vs aligned LR0.03. Descriptive comparison, not alignment-only causal evidence. No newly tuned setting.'))
    tails=[];rng=np.random.default_rng(20261024)
    for candidate,reference in [('fixed_capw','fixed_visible'),('meta_capw','meta_visible'),('meta_capw','fixed_capw')]:
        for metric in ['pve_h_mm','pve_clear_mm','pve_all_mm']:
            values=np.array([np.mean([float(rec[i][reference]['metrics'][metric]-rec[i]['G0']['metrics'][metric]>5)-float(rec[i][candidate]['metrics'][metric]-rec[i]['G0']['metrics'][metric]>5) for i in g]) for _,g in sorted(groups.items())])
            boot=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
            tails.append(dict(candidate=candidate,reference=reference,metric=metric,source_equal_tail_rate_reduction_pp=float(values.mean()*100),ci95_pp=(np.percentile(boot,[2.5,97.5])*100).tolist()))
    exp.rt.write(exp.OUT/'analysis/paired_tail_rates.json',dict(**common,comparisons=tails,exploratory=True,threshold_mm=5,source_equal=True))
    online={}
    for name in exp.CONFIGS:
        rows=[exp.read(f) for f in (exp.OUT/'inference'/name).glob('*.json')];steps=[t for r in rows for t in r.get('trace',[])];times=[r['seconds'] for r in rows if 'seconds' in r]
        online[name]=dict(adapted=sum(bool(r.get('trace')) for r in rows),cap_cases=sum(any(t.get('cap_applied',False) for t in r.get('trace',[])) for r in rows),cap_steps=sum(t.get('cap_applied',False) for t in steps),steps=len(steps),runtime_mean_seconds=float(np.mean(times)),runtime_median_seconds=float(np.median(times)))
    exp.rt.write(exp.OUT/'analysis/online_update_summary.json',dict(**common,methods=online,execution='Observed mixed reused/sealed inference times; sixteen independent workers on eight H800; not from-zero training cost'))
    print(json.dumps({k:{x:v for x,v in val.items() if x!='receipts'} for k,val in status.items()}),flush=True)
if __name__=='__main__':main()
