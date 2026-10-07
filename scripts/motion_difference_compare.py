"""Sealed, paired-basis source comparisons for the motion evidence screen."""
import json,collections
from pathlib import Path
import numpy as np
from motionttt.motion_evidence.runtime import OUT,plan
from motionttt.expansion.common import write,sha256_file,BASIS_SEEDS

def summarize():
    plan();records=json.loads((OUT/'evaluation/development/records.json').read_text());rates=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers'];result={'formal_unseen_test':False,'same_basis_paired':True,'comparisons':{},'plan_sha256':sha256_file(OUT/'plan.json'),'analysis_source_sha256':sha256_file(Path(__file__))}
    for policy in ('sgd','clip'):
        for refmode,refpolicy in [('uv_pairs',policy),('uv','sgd')]:
            key=f'delta_{policy}_vs_{refmode}_{refpolicy}';entry={};fields=('hidden_pve_mm','visible_pve_mm','all_pve_mm','boundary_velocity_error_mm_s','velocity_error_mm_s','acceleration_error_mm_s2')
            for field in fields:
                groups=collections.defaultdict(list);seedgroups={s:collections.defaultdict(list) for s in BASIS_SEEDS};tails=[]
                for row in records:
                    if row.get('unavailable'):continue
                    ms=row['metrics'];changes=[]
                    for seed in BASIS_SEEDS:
                        a=f'delta_{policy}_b{seed}_m{rates["delta"]}_capsule';b=f'{refmode}_{refpolicy}_b{seed}_m{rates[refmode]}_capsule'
                        if a not in ms or b not in ms or ms[a].get(field) is None or ms[b].get(field) is None:continue
                        change=ms[b][field]-ms[a][field];changes.append(change);seedgroups[seed][row['source_group']].append(change)
                        if field=='hidden_pve_mm':tails.append(change < -5)
                    if len(changes)==3:groups[row['source_group']].append(np.mean(changes))
                values=np.array([np.mean(v) for _,v in sorted(groups.items())]);rng=np.random.default_rng(20261007);bootstrap=rng.choice(values,(10000,len(values))).mean(1)
                entry[field]={'gain':float(values.mean()),'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),'sources':len(values),'source_positive_fraction':float((values>0).mean()),'per_basis_gain':{str(s):float(np.mean([np.mean(v) for v in seedgroups[s].values()])) for s in BASIS_SEEDS},'sign_positive':int((values>0).sum()),'sign_negative':int((values<0).sum())}
                if tails:entry[field]['paired_worse_than_5mm_fraction']=float(np.mean(tails))
            result['comparisons'][key]=entry
    write(OUT/'evaluation/development/paired_basis_controls.json',result);print(json.dumps(result,indent=2))
