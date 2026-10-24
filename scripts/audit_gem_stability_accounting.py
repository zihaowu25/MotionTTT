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
    print(json.dumps({k:{x:v for x,v in val.items() if x!='receipts'} for k,val in status.items()}),flush=True)
if __name__=='__main__':main()
