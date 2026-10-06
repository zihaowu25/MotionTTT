"""Predeclared development selection with source-level paired uncertainty."""
import json,numpy as np
from .common import OUT,load_plan,write

def compare(records,names,reference='M0'):
    groups={};conditions=[];seed_groups=[{} for _ in names]
    for r in records:
        m=r['metrics']
        if reference not in m or any(n not in m for n in names):continue
        b=m[reference]
        if b['hidden_pve_mm'] is None or any(m[n]['hidden_pve_mm'] is None for n in names):continue
        hidden=float(np.mean([b['hidden_pve_mm']-m[n]['hidden_pve_mm'] for n in names]))
        visible=float(np.mean([m[n]['visible_pve_mm']-b['visible_pve_mm'] for n in names]))
        boundary=float(np.mean([m[n]['boundary_velocity_error_mm_s']-b['boundary_velocity_error_mm_s'] for n in names]))
        seconds=float(np.mean([m[n]['seconds'] for n in names]));entry={'id':r['id'],'gain':hidden,'visible_increase':visible,'boundary_increase':boundary,'seconds':seconds,'tail_increase':float(np.mean([m[n]['hidden_pve_mm']-m['B0']['hidden_pve_mm']>5 for n in names]))-float(b['hidden_pve_mm']-m['B0']['hidden_pve_mm']>5),'source':r['source_group']}
        groups.setdefault(r['source_group'],[]).append(entry);conditions.append(entry)
        for i,n in enumerate(names):seed_groups[i].setdefault(r['source_group'],[]).append(b['hidden_pve_mm']-m[n]['hidden_pve_mm'])
    if not groups:return {'eligible':False,'reason':'no common finite conditions','conditions':0,'sources':0}
    gains=np.asarray([np.mean([x['gain'] for x in v]) for v in groups.values()]);rng=np.random.default_rng(20261006);ci=np.quantile(rng.choice(gains,(10000,len(gains))).mean(1),[.025,.975]);seed_means=[float(np.mean([np.mean(v) for v in g.values()])) for g in seed_groups]
    result={'gain_mm':float(gains.mean()),'ci95_mm':ci.tolist(),'positive_sources':int((gains>0).sum()),'positive_fraction':float((gains>0).mean()),'seed_gains_mm':seed_means,'visible_increase_mm':float(np.mean([np.mean([x['visible_increase'] for x in v]) for v in groups.values()])),'boundary_increase_mm_s':float(np.mean([np.mean([x['boundary_increase'] for x in v]) for v in groups.values()])),'tail5mm_fraction_increase':float(np.mean([x['tail_increase'] for x in conditions])),'seconds':float(np.mean([np.mean([x['seconds'] for x in v]) for v in groups.values()])),'conditions':len(conditions),'sources':len(groups),'source_gains':{s:float(np.mean([x['gain'] for x in v])) for s,v in groups.items()},'methods':names,'reference':reference}
    rules={'gain_at_least_1mm':result['gain_mm']>=1.,'positive_source_fraction_70':result['positive_fraction']>=.7,'all_three_seeds_positive':len(names)==3 and all(x>0 for x in seed_means),'visible_increase_le_0_5':result['visible_increase_mm']<=.5,'boundary_increase_le_1':result['boundary_increase_mm_s']<=1.,'tail_increase_le_2pp':result['tail5mm_fraction_increase']<=.02}
    result.update(rules=rules,eligible=all(rules.values()));return result

def summarize():
    plan=load_plan();records=json.loads((OUT/'evaluation/development/all/records.json').read_text());locked=json.loads((OUT/'calibration/locked_learning_rates.json').read_text());candidates={};oracle={}
    for kind,multiplier in locked['multipliers'].items():
        names=[f'E2_{kind}_b{s}_lr{multiplier}' for s in plan['basis_seeds']];candidates['E2_'+kind]=compare(records,names)
    for key in plan['cells']:
        names=[f'E1_oracle_control_{key}_s{s}' for s in plan['support_seeds']];oracle[key]=compare(records,names)
    names=[f'E1_observed_v2_same_matched_near_s{s}' for s in plan['support_seeds']];candidates['E1_observed']=compare(records,names)
    qualified=[(name,r) for name,r in candidates.items() if r['eligible']]
    qualified.sort(key=lambda x:(-x[1]['gain_mm'],x[1]['seconds'],x[0]))
    if len(qualified)>1 and qualified[0][1]['gain_mm']-qualified[1][1]['gain_mm']<.25:qualified[:2]=sorted(qualified[:2],key=lambda x:(x[1]['seconds'],x[0]))
    write(OUT/'selection.json',{'version':'ttt_expansion_v1','split':'development','candidates':candidates,'oracle_support_controls_not_deployable':oracle,'promoted':[x[0] for x in qualified[:2]],'training_required':bool(qualified),'selection_closed':True,'sealed_used':False,'additional_unregistered_candidates_allowed':False,'note':'E3 tests at most two top deployable diagnostic candidates even if promotion fails; final promotion repeated only for predeclared E3 policies; no candidate triggers no training'})
