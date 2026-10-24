"""Full observed-development confirmation of visible TTT and bounded updates.

Historical sources/checkpoints/caches remain immutable. Label-free inference,
independent full-mesh evaluation, and statistical interpretation are separate.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import numpy as np
import gem_tail_controls as historical
from motionttt.experiments.gem import runtime as rt

OUT = ROOT / 'assets/runs/gem_stability_confirmation_v2'
CONFIGS = {
    'fixed_visible': dict(basis='fixed', visible_weight=1., inner_lr=.03, cap=None),
    'fixed_capw': dict(basis='fixed', visible_weight=1., inner_lr=.03, cap='train_original_p75'),
    'meta_visible': dict(basis='meta', visible_weight=1., inner_lr=.03, cap=None),
    'meta_capw': dict(basis='meta', visible_weight=1., inner_lr=.03, cap='train_original_p75'),
}
CAPPED_UPDATE = historical.adapt_capped
ATTEMPT = ROOT / 'assets/runs/gem_stability_confirmation_v1'
HISTORY = historical.OUT
META = historical.OLD
METRICS = ['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s',
           'velocity_mm_s','acceleration_mm_s2','boundary_acceleration_mm_s2']

def read(path):
    return json.loads(Path(path).read_text())


def source_files():
    return {str(p.relative_to(ROOT)): rt.sha(p) for p in [Path(__file__),
        ROOT/'scripts/gem_tail_controls.py', ROOT/'scripts/gem_constraints_short.py',
        ROOT/'motionttt/ttt/episodic.py', ROOT/'motionttt/ttt/objectives.py',
        ROOT/'motionttt/ttt/fast_weights.py',ROOT/'motionttt/backbones/gem/adapter.py']}


def plan():
    rt.verify_seal()
    old=read(HISTORY/'plan.json')
    assert rt.sha(META/'training/coverage_visible/final.pt')==old['meta_checkpoint_sha']
    rows=rt.rows('development')
    value=dict(version='gem_stability_confirmation_v2',date='2026-10-24',
        source_sha=rt.sha(Path(__file__)),sources=source_files(),
        attempt_v1_plan_sha=rt.sha(ATTEMPT/'plan.json'),
        old_plan_sha=rt.sha(META/'plan.json'),old_seal_sha=old['old_seal_sha'],
        previous_trial_plan_sha=rt.sha(HISTORY/'plan.json'),
        meta_checkpoint_sha=old['meta_checkpoint_sha'],cap_weight_norm=old['cap_weight_norm'],
        cap_rule=old['cap_rule'],configurations=CONFIGS,
        evaluation_ids=[r['job']['id'] for r in rows],
        visual_ids=old['visual_ids'],observed_development=True,
        selection='All 224 development conditions; no selection from new outcomes; fixed final step 3',
        inference='Two sealed RGB-remasked supports; full50 DDIM; rank96; per-video reset; frozen roots; no 3D labels',
        external='All existing 210 known-camera chunks and 17 known-camera full EMDB sequences; retain NA and fallback',
        primary_comparisons=['fixed_capw vs G0','fixed_capw vs old_fixed','meta_capw vs fixed_capw'],
        checkpoint_selection='Only the previous fixed final64 Meta B checkpoint; no new training or best-seed selection')
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==value
    else:rt.write(OUT/'plan.json',value)
    print(json.dumps(dict(plan_sha=rt.sha(OUT/'plan.json'),conditions=len(rows),cap=value['cap_weight_norm'])),flush=True)


def bound_plan():
    p=read(OUT/'plan.json')
    assert p['sources']==source_files()
    assert p['previous_trial_plan_sha']==rt.sha(HISTORY/'plan.json')
    assert p['old_seal_sha']==rt.sha(rt.OUT/'protocol/seal.json')
    assert p['meta_checkpoint_sha']==rt.sha(META/'training/coverage_visible/final.pt')
    return p


def capped_update(adapter, episode, cfg, threshold):
    from motionttt.ttt.episodic import AdaptationFailure
    if episode.get('contains_labels') is not False:
        raise ValueError('Online episode must be label-free')
    if not episode.get('supports'):
        raise AdaptationFailure('No reliable support views; frozen fallback')
    return CAPPED_UPDATE(adapter, episode, cfg, threshold)


def install():
    historical.OUT=OUT
    historical.CONFIGS=CONFIGS
    historical.adapt_capped=capped_update
    historical.bound_plan=bound_plan


def reuse():
    p=bound_plan();count=0
    cfg=read(rt.OUT/'protocol/online.json')
    for name in CONFIGS:
        source_name='coverage_visible_final' if name=='meta_visible' else name
        old=META if name=='meta_visible' else HISTORY
        for ident in p['evaluation_ids']:
            source=ATTEMPT/'inference'/name/(ident+'.json')
            original=ATTEMPT/'predictions'/name/ident/'body.npz'
            if not source.exists():
                source=old/'inference'/source_name/(ident+'.json')
                original=old/'predictions'/source_name/ident/'body.npz'
            if not source.exists():continue
            rec=read(source)
            assert rec['labels_read'] is False and rec['status']=='complete' 
            assert rec['prediction']['config']==cfg
            assert rec['prediction']['input_sha']==read(rt.OUT/'inputs'/ident/'receipt.json')['episode_sha256']
            assert rt.sha(original)==rec['prediction']['prediction_sha256']
            dest=OUT/'predictions'/name/ident/'body.npz';dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():os.link(original,dest)
            assert rt.sha(dest)==rt.sha(original)
            binding=dict(plan_sha=rt.sha(OUT/'plan.json'),source_sha=p['source_sha'],
                checkpoint_sha=p['meta_checkpoint_sha'] if CONFIGS[name]['basis']=='meta' else None,
                name=name,config=CONFIGS[name])
            rec.update(binding=binding,reused_from=dict(record=str(source),sha=rt.sha(source)),root_roundoff_m=rec.get('root_roundoff_m',0.))
            rt.write(OUT/'inference'/name/(ident+'.json'),rec);count+=1
    print('Reused verified immutable predictions using hard links:',count,flush=True)


def summarize():
    p=bound_plan();rows=rt.rows('development');records={};names=['G0','old_fixed',*CONFIGS]
    for row in rows:
        ident=row['job']['id'];records[ident]={}
        for name in names:
            src=rt.OUT/'evaluation'/('g0' if name=='G0' else 'fixed_k3')/(ident+'.json') if name in ['G0','old_fixed'] else OUT/'evaluation'/name/(ident+'.json')
            rec=read(src);metrics=rec.get('metrics') or {}
            if name in ['G0','old_fixed']:metrics={k.removeprefix('full_'):v for k,v in metrics.items() if k.startswith('full_')}
            if name in CONFIGS:assert rec['labels_read'] is False
            records[ident][name]=dict(source=row['job']['source_group'],status=rec['status'],
                fallback=rec.get('fallback',rec.get('fallback_reason')),metrics=metrics,record_sha=rt.sha(src))
    common=[i for i in records if all(all(records[i][n]['metrics'].get(k) is not None and np.isfinite(records[i][n]['metrics'][k]) for k in METRICS) for n in names)]
    groups={}
    for i in common:groups.setdefault(records[i]['G0']['source'],[]).append(i)
    rng=np.random.default_rng(20261024);res={}
    for name in names:
        stats={}
        for metric in METRICS:
            vals=np.array([np.mean([records[i][name]['metrics'][metric] for i in ids]) for _,ids in sorted(groups.items())])
            st=dict(mean=float(vals.mean()))
            for ref in ['G0','old_fixed','fixed_visible','meta_visible','fixed_capw']:
                gain=np.array([np.mean([records[i][ref]['metrics'][metric]-records[i][name]['metrics'][metric] for i in ids]) for _,ids in sorted(groups.items())])
                boot=gain[rng.integers(len(gain),size=(10000,len(gain)))].mean(1)
                st[ref+'_gain']=float(gain.mean());st[ref+'_ci95']=np.percentile(boot,[2.5,97.5]).tolist();st[ref+'_source_wins']=int((gain>.001).sum())
            diff=np.array([records[i][name]['metrics'][metric]-records[i]['G0']['metrics'][metric] for i in common])
            st.update(condition_wins=int((diff<-.001).sum()),degradation_gt5=int((diff>5).sum()),
                p95_degradation=float(np.percentile(diff,95)),worst_degradation=float(diff.max()),
                worst_ids=sorted(common,key=lambda i:records[i][name]['metrics'][metric]-records[i]['G0']['metrics'][metric],reverse=True)[:4])
            stats[metric]=st
        res[name]=dict(metrics=stats,conditions=len(records),valid=len(common),sources=len(groups),
            input_failures=sum(records[i][name]['status']=='input_failure' for i in records),
            fallbacks=sum(records[i][name]['fallback'] is not None for i in records))
    rt.write(OUT/'summary.json',dict(plan_sha=rt.sha(OUT/'plan.json'),results=res,paired_records=records,
        valid_ids=common,NA_ids=sorted(set(records)-set(common)),observed_development=True,
        inference_no_label_selection=True,bootstrap_iterations=10000,CI_multiple_comparisons_adjusted=False))
    print(json.dumps({n:{k:round(v['mean'],4) for k,v in r['metrics'].items()} for n,r in res.items()}),flush=True)


def main():
    pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['plan','reuse','infer','evaluate','summarize'])
    pa.add_argument('--name',choices=CONFIGS,default='fixed_visible');pa.add_argument('--rank',type=int,default=0);pa.add_argument('--workers',type=int,default=2);a=pa.parse_args()
    if a.stage=='plan':plan()
    elif a.stage=='reuse':reuse()
    elif a.stage=='summarize':summarize()
    else:
        install();getattr(historical,a.stage)(a.name,a.rank,a.workers)

if __name__=='__main__':main()
