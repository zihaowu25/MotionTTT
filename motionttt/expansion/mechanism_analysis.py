"""Offline paired-basis sensitivities and replay-gradient diagnostic summaries.
The original fixed-M0 promotion gates remain unchanged.
"""
import json
import numpy as np
from .common import *

def paired(records,names,references):
    assert len(names)==len(references);groups={};seed_groups=[{} for _ in names]
    for row in records:
        m=row['metrics']
        if any(n not in m for n in names+references):continue
        if any(m[n]['hidden_pve_mm'] is None for n in names+references):continue
        gain=[m[b]['hidden_pve_mm']-m[n]['hidden_pve_mm'] for n,b in zip(names,references)];s=row['source_group'];groups.setdefault(s,[]).append(float(np.mean(gain)))
        for i,g in enumerate(gain):seed_groups[i].setdefault(s,[]).append(g)
    if not groups:return {'conditions':0,'sources':0}
    values=np.asarray([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261006)
    return {'gain_mm':float(values.mean()),'ci95_mm':np.quantile(rng.choice(values,(10000,len(values))).mean(1),[.025,.975]).tolist(),'sources':len(groups),'conditions':sum(map(len,groups.values())),'positive_source_fraction':float((values>0).mean()),'seed_gains_mm':[float(np.mean([np.mean(v) for v in g.values()])) for g in seed_groups],'methods':names,'references':references,'reference_basis_matched':True,'selection_gate_changed':False}

def summarize():
    p=load_plan();records=json.loads((OUT/'evaluation/development/all/records.json').read_text());locked=json.loads((OUT/'calibration/locked_learning_rates.json').read_text())['multipliers'];refs=['M0','M0_basis20261006','M0_basis20261007'];analyses={}
    for kind in locked:
        names=[f'E2_{kind}_b{s}_lr{locked[kind]}' for s in BASIS_SEEDS];analyses[kind+'_vs_matched_M0']=paired(records,names,refs)
        if kind!='original':analyses[kind+'_vs_calibrated_original']=paired(records,names,[f'E2_original_b{s}_lr{locked["original"]}' for s in BASIS_SEEDS])
    analyses['rank192_vs_nested96']=paired(records,[f'E2_rank192_b{s}_lr{locked["rank192"]}' for s in BASIS_SEEDS],[f'E2_nested96_b{s}_lr{locked["nested96"]}' for s in BASIS_SEEDS])
    write(OUT/'analysis/basis_matched_capacity.json',{'paired':analyses,'locked_train_rates':locked,'note':'Primary gates use the predeclared historical M0; these controls avoid interpreting basis changes or learning-rate calibration alone as capacity/location gains','precision':'fresh same-precision predictions'})
    entries=[json.loads(path.read_text()) for path in (OUT/'offline_diagnostics').glob('*.json')];byid={r['id']:r for r in records};diagnostic={}
    for kind in locked:
        vals=[];groups={}
        for r in entries:
            v=r['variants'].get(kind,{})
            if v.get('status')!='complete':continue
            self_name=f'E2_{kind}_b20261005_lr{locked[kind]}';metrics=byid[r['id']]['metrics'];self_gain=metrics['B0']['hidden_pve_mm']-metrics[self_name]['hidden_pve_mm'];vals.append(v);groups.setdefault(r['source_group'],[]).append({'oracle_gain':v['GT_direction_gain_mm'],'self_gain':self_gain})
        if not vals:continue
        cos=[v['cosine'] for v in vals if v['cosine'] is not None];diagnostic[kind]={'conditions':len(vals),'sources':len(groups),'cosine_median':float(np.median(cos)) if cos else None,'negative_cosine_fraction':float(np.mean(np.array(cos)<0)) if cos else None,'source_equal_oracle_direction_gain_mm':float(np.mean([np.mean([v['oracle_gain'] for v in g]) for g in groups.values()])),'source_equal_self_gain_mm':float(np.mean([np.mean([v['self_gain'] for v in g]) for g in groups.values()]))}
    write(OUT/'analysis/offline_direction_summary.json',{'variants':diagnostic,'deployable':False,'GT_used_for_diagnostic_updates':True,'not_mathematical_upper_bound':True,'gradient_domain':'three frozen diffusion replay states; final score from complete 50-step generation','norm_matching':'each GT direction step norm matched to the same-current-weight self gradient','diagnostic_source_count':len({r['source_group'] for r in entries})})
    return analyses,diagnostic
