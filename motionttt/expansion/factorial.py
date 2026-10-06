"""Offline source-paired factorial contrasts, including all retained failures."""
import json,itertools,numpy as np
from .common import *
from .prepare import CELLS

def interval(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return None
    rng=np.random.default_rng(20261006)
    return {'mean':float(x.mean()),'ci95':np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975]).tolist(),'sources':len(x),'positive_sources':int((x>0).sum())}


def analyze():
    p=load_plan();rows=p['development'];records=json.loads((OUT/'evaluation/development/all/records.json').read_text());by_id={r['id']:r for r in records};availability={};counts={};strict=[]
    for row in rows:
        identifier=row['job']['id'];counts[identifier]={};complete=True
        for key in CELLS:
            vals=[]
            for seed in SUPPORT_SEEDS:
                receipt=support_dir(row,key,seed,'oracle_control')/'receipt.json';r=json.loads(receipt.read_text());ready=r['status']=='ready';complete &= ready
                availability.setdefault(key,[]).append(ready)
                if ready:
                    vals.append({'targets':sum(x['targets'] for x in r['supports']),'purity_mean':float(np.mean([x['reliable_target_purity'] for x in r['supports']])),'seconds':r['seconds']})
            counts[identifier][key]=vals
        if complete:strict.append(identifier)
    output={'plan_sha256':sha256_file(OUT/'plan.json'),'split':'development','track':'known_synthetic_interval_and_part_mechanism_only','total_conditions':len(rows),'strict_all_eight_all_three_seeds_conditions':len(strict),'strict_ids':strict,'availability':{k:{'ready':sum(v),'total':len(v),'fraction':float(np.mean(v))} for k,v in availability.items()},'effects':{},'full_conditions_with_fallback':{},'support_counts_and_purity':counts}
    factors={'part':(0,'same','other'),'duration':(1,'matched','mismatched'),'motion':(2,'near','far')}
    for balanced,prefix in [(False,'E1_oracle_control_'),(True,'E1_balanced_')]:
        block={}
        for factor,(index,good,bad) in factors.items():
            sources={};per_seed={s:{} for s in SUPPORT_SEEDS}
            for identifier in strict:
                record=by_id[identifier];metrics=record['metrics'];difference=[]
                for seed in SUPPORT_SEEDS:
                    names_good=[prefix+k+f'_s{seed}' for k in CELLS if k.split('_')[index]==good]
                    names_bad=[prefix+k+f'_s{seed}' for k in CELLS if k.split('_')[index]==bad]
                    if any(n not in metrics or metrics[n]['hidden_pve_mm'] is None for n in names_good+names_bad):continue
                    gain=float(np.mean([metrics[n]['hidden_pve_mm'] for n in names_bad])-np.mean([metrics[n]['hidden_pve_mm'] for n in names_good]))
                    difference.append(gain);per_seed[seed].setdefault(record['source_group'],[]).append(gain)
                if len(difference)==3:sources.setdefault(record['source_group'],[]).append(float(np.mean(difference)))
            block[factor]={'definition':f'{bad} hidden PVE minus {good}; positive favors {good}','source_equal':interval([np.mean(v) for v in sources.values()]),'seed_source_equal':{str(s):interval([np.mean(v) for v in g.values()]) for s,g in per_seed.items()}}
        output['effects']['target_count_balanced' if balanced else 'all_erased_targets']=block
    for key in CELLS:
        sources={}
        for record in records:
            m=record['metrics'];names=[f'E1_oracle_control_{key}_s{s}' for s in SUPPORT_SEEDS]
            if 'M0' not in m or any(n not in m for n in names):continue
            sources.setdefault(record['source_group'],[]).append(float(np.mean([m['M0']['hidden_pve_mm']-m[n]['hidden_pve_mm'] for n in names])))
        output['full_conditions_with_fallback'][key]=interval([np.mean(v) for v in sources.values()])
    output['interpretation']='Factorial effects use common constructible conditions; full-condition fallback-inclusive gains and availability are separate. Oracle controls are not deployable evidence.'
    write(OUT/'analysis/E1_factorial.json',output);return output
