"""Predeclared E3 follow-up on at most two development-screened structures.
Prediction code has no label imports; output is always the declared last step.
"""
import json,dataclasses,fcntl,time
from pathlib import Path
import torch
from .common import *
from .experiment import variant_id
from .update import run


def lock():
    load_plan();selection=json.loads((OUT/'selection.json').read_text())
    destination=OUT/'E3/plan.json'
    if destination.exists():
        result=json.loads(destination.read_text())
        assert result['selection_sha256']==sha256_file(OUT/'selection.json')
        assert result['module_sha256']==sha256_file(Path(__file__))
        return result
    ranked=sorted(selection['candidates'].items(),key=lambda x:(-x[1].get('gain_mm',float('-inf')),x[1].get('seconds',float('inf')),x[0]))[:2]
    keys=selection['oracle_support_controls_not_deployable']
    # Mechanism controls may choose a policy, but final gains require the observed track.
    best_policy=min(keys,key=lambda k:(-keys[k].get('gain_mm',float('-inf')),k))
    chosen=[]
    for name,metric in ranked:
        kind='original' if name=='E1_observed' else name.removeprefix('E2_')
        chosen.append({'name':name,'kind':kind,'default_support':'observed' if name=='E1_observed' else 'original','key':'same_matched_near' if name=='E1_observed' else 'original','mechanism_gain_mm':metric.get('gain_mm')})
    result={'plan_sha256':sha256_file(OUT/'plan.json'),'selection_sha256':sha256_file(OUT/'selection.json'),'module_sha256':sha256_file(Path(__file__)),'candidates':chosen,'best_mechanism_policy':best_policy,'maximum_candidates':2,'support_seeds':SUPPORT_SEEDS,'basis_seeds':BASIS_SEEDS,'steps':[0,1,3,5],'policies':['sgd','clip','bound'],'trend_supports':['interior','continuation','wholebody'],'support_tracks':['observed_v2'],'promotion_required_before_training':True,'outputs_selected_by_test_loss':False,'causal_prediction_claim':False,'three_seed_pairs':list(zip(SUPPORT_SEEDS,BASIS_SEEDS))}
    write(destination,result);return result


def prepare_worker(rank,workers):
    p=lock()
    from .trend_prepare import worker
    for kind in ('interior','continuation','wholebody'):
        worker(rank,workers,split='development',keys=[p['best_mechanism_policy']],tracks=['observed_e3'],kind=kind)


def configuration(candidate,basis_seed,support_seed,policy='sgd',steps=3,trend=None):
    e3=lock();cal=json.loads((OUT/'calibration/summary.json').read_text());rates=json.loads((OUT/'calibration/locked_learning_rates.json').read_text())
    kind=candidate['kind'];entry=cal['variants'][f'{kind}_b{basis_seed}']
    lr=BASE_LR if candidate['name']=='E1_observed' else entry['calibrated_lr']*rates['multipliers'][kind]
    key=candidate['key'];track='observed_v2';source=candidate['default_support']
    if trend is not None:
        key=e3['best_mechanism_policy']+(('-'+trend) if trend!='interior' else '')
        source='observed';track='observed_e3'
    return {'stage':'E3','candidate':candidate['name'],'kind':kind,'basis_seed':basis_seed,'support_seed':support_seed,'key':key,'support_source':source,'track':track,'lr':lr,'steps':steps,'policy':policy,'clip':entry['clip_p95'],'bound':entry['visible_bound_p95_mm'],'trend':trend,'module_sha256':sha256_file(Path(__file__)),'E3_plan_sha256':sha256_file(OUT/'E3/plan.json')}


def name(cfg):
    task=cfg['trend'] or 'default'
    return f"E3_{cfg['candidate']}_{task}_{cfg['policy']}_step{cfg['steps']}_s{cfg['support_seed']}"


def worker(rank,workers,limit=None):
    e3=lock();review=json.loads((OUT/'E3/input_visual_audit/review.json').read_text())
    assert review['approved'] and review['actual_image_inspection'] and review['plan_sha256']==sha256_file(OUT/'plan.json')
    assert review['export_sha256']==sha256_file(OUT/'E3/input_visual_audit/export.json')
    rows=load_plan()['development'][rank::workers]
    if limit:rows=rows[:limit]
    for row in rows:
        for candidate in e3['candidates']:
            for ss,bs in e3['three_seed_pairs']:
                specifications=[('sgd',n,None) for n in (1,3,5)]+[('clip',3,None),('bound',3,None)]+[('sgd',3,t) for t in e3['trend_supports']]
                for policy,steps,trend in specifications:
                    cfg=configuration(candidate,bs,ss,policy,steps,trend)
                    saved_steps=[steps]  # Independent fixed-step trials: a step-5 fallback cannot erase step-1/3 results.
                    configs={n:dict(cfg,steps=n) for n in saved_steps}
                    if all(completed(row,name(c),c) for c in configs.values()):continue
                    if retained(row):
                        for c in configs.values():
                            write(result_path(row,name(c))/'receipt.json',{'complete':True,'labels_read':False,'status':'unavailable','reason':row['reason'],'configuration':c,'configuration_sha256':digest(c),'plan_sha256':sha256_file(OUT/'plan.json'),'condition_id':row['job']['id'],'source_group':row['job']['source_group'],'variant':name(c),'seconds':0.})
                        continue
                    ep,cache=original_inputs(row);receipt_path=None
                    if cfg['support_source']=='observed':
                        fresh,cc,receipt=support_inputs(row,cfg['key'],ss,cfg['track'])
                        receipt_path=support_dir(row,cfg['key'],ss,cfg['track'])/'receipt.json'
                        if fresh is None:ep=dataclasses.replace(ep,support=[])
                        else:ep,cache=fresh,cc
                    a=adapter(cfg['kind'],bs);torch.cuda.reset_peak_memory_stats()
                    outputs,_,trace=run(a,cache,ep,lr=cfg['lr'] or BASE_LR,steps=steps,policy=policy,clip=cfg['clip'],bound=cfg['bound'],save_steps=saved_steps)
                    for step,c in configs.items():
                        # A saved intermediate is a declared output, not a loss-selected checkpoint.
                        meta=dict(trace,configuration=c,spec=a.spec(),executed_steps=steps,reported_step=step,trace=trace['trace'][:step],cost_scope='independent fixed-step inference; isolated timing profiled separately',support_receipt_sha256=sha256_file(receipt_path) if receipt_path else None,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
                        seal_prediction(row,name(c),outputs[step],ep.targets,meta)
                    a.close()
        print('E3 predicted',row['job']['id'],flush=True)
