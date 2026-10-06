"""Calibration and sealed inference; no body-label imports."""
import json,time,fcntl,dataclasses
from pathlib import Path
import numpy as np,torch
from .common import *
from .adapter import KINDS
from .update import run,baseline,support_rms,rms
from motionttt.ttt.geometry import recovery_loss,InvalidObservationGeometry

def calibrate(rank=0,workers=1):
    p=load_plan();rows=p['train_diagnostic'][rank::workers]
    for row in rows:
        path=OUT/'calibration/cases'/(row['job']['id']+'.json')
        if path.exists():continue
        record={'id':row['job']['id'],'source_group':row['job']['source_group'],'labels_read':False,'variants':{}}
        if retained(row):record['status']='unavailable';write(path,record);continue
        ep,cache=original_inputs(row)
        for seed in BASIS_SEEDS:
            for kind in KINDS:
                a=adapter(kind,seed);name=kind+f'_b{seed}'
                try:
                    w=a.initial_weight();loss,_=recovery_loss(a,cache,ep,w,'similarity',2);g=torch.autograd.grad(loss,w)[0]
                    reference_output=support_rms(a,cache,ep,-BASE_LR*g)
                    result={'gradient_norm':float(g.norm()),'rms_mm':reference_output,'status':'ready','spec':a.spec()}
                    if kind=='original':
                        outs,_,trace=run(a,cache,ep,save_steps=(3,));result['visible_output_rms_mm']=rms(outs[3],outs[0],ep.O);result['three_step_status']=trace['status']
                    record['variants'][name]=result
                except InvalidObservationGeometry as exc:record['variants'][name]={'status':'fallback','reason':str(exc)}
                a.close()
        write(path,record);print('calibrated expansion',row['job']['id'],flush=True)

def summarize_calibration():
    p=load_plan();records=[json.loads((OUT/'calibration/cases'/(r['job']['id']+'.json')).read_text()) for r in p['train_diagnostic']]
    output={'labels_read':False,'selection_split':'train','plan_sha256':sha256_file(OUT/'plan.json'),'records':len(records),'variants':{}}
    for seed in BASIS_SEEDS:
        ref=[r['variants'].get(f'original_b{seed}',{}).get('rms_mm') for r in records];ref=[x for x in ref if x is not None and x>0];target=float(np.median(ref)) if ref else None
        for kind in KINDS:
            name=kind+f'_b{seed}';vals=[r['variants'].get(name,{}) for r in records];rms_values=[x['rms_mm'] for x in vals if x.get('rms_mm',0)>0];norms=[x['gradient_norm'] for x in vals if x.get('gradient_norm',0)>0]
            original=[r['variants'].get(f'original_b{seed}',{}) for r in records];visible=[x['visible_output_rms_mm'] for x in original if x.get('three_step_status')=='complete']
            factor=target/float(np.median(rms_values)) if target is not None and rms_values else None
            output['variants'][name]={'base_lr':BASE_LR,'factor':factor,'calibrated_lr':BASE_LR*factor if factor is not None else None,'clip_p95':float(np.quantile(norms,.95)) if norms else None,'visible_bound_p95_mm':float(np.quantile(visible,.95)) if visible else None,'rms_reference_mm':target,'valid_cases':len(rms_values)}
    write(OUT/'calibration/summary.json',output)

def configs(stage):
    if stage=='controls':
        return [{'stage':'controls','kind':'original','basis_seed':s,'key':'original','lr':BASE_LR,'steps':3,'mode':'similarity','name':'M0' if s==20261005 else f'M0_basis{s}','update_policy':'sgd'} for s in BASIS_SEEDS]+[{'stage':'controls','kind':'original','basis_seed':20261005,'key':'original','lr':BASE_LR,'steps':3,'mode':'full2d','name':'T2','update_policy':'sgd'}]
    if stage=='E1':
        p=load_plan();return [{'stage':'E1','kind':'original','basis_seed':20261005,'support_seed':s,'key':k,'track':track,'lr':BASE_LR,'steps':3,'update_policy':'sgd'} for track in ['oracle_control','observed'] for k in (p['cells'] if track=='oracle_control' else ['same_matched_near']) for s in SUPPORT_SEEDS]
    if stage in ('E2_train','E2_development'):
        cal=json.loads((OUT/'calibration/summary.json').read_text());result=[]
        for kind in KINDS:
            for seed in BASIS_SEEDS:
                base=cal['variants'][f'{kind}_b{seed}']['calibrated_lr']
                for multiplier in [.3,1.,3.]:
                    result.append({'stage':'E2','kind':kind,'basis_seed':seed,'key':'original','lr':base*multiplier if base is not None else None,'multiplier':multiplier,'steps':3,'update_policy':'sgd'})
                result.append({'stage':'E2','kind':kind,'basis_seed':seed,'key':'original','lr':BASE_LR,'multiplier':'raw','steps':3,'update_policy':'sgd'})
        if stage=='E2_development':
            locked=json.loads((OUT/'calibration/locked_learning_rates.json').read_text())
            result=[c for c in result if c['multiplier']=='raw' or c['multiplier']==locked['multipliers'][c['kind']]]
        return result
    raise ValueError(stage)

def variant_id(config):
    if config['stage']=='controls':return config['name']
    if config['stage']=='E1':return f"E1_{config['track']}_{config['key']}_s{config['support_seed']}"
    return f"E2_{config['kind']}_b{config['basis_seed']}_lr{config['multiplier']}"

def predict_worker(stage,rank,workers,limit=None):
    p=load_plan()
    if stage=='E1':
        review=json.loads((OUT/'input_visual_audit/review.json').read_text());assert review['approved'] and review['actual_image_inspection'] and review['plan_sha256']==sha256_file(OUT/'plan.json')
        assert review['export_sha256']==sha256_file(OUT/'input_visual_audit/export.json')
    rows=(p['train_diagnostic'] if stage=='E2_train' else p['development'])[rank::workers]
    if limit:rows=rows[:limit]
    configurations=configs(stage);resident={}
    for row in rows:
        for cfg in configurations:
            variant=variant_id(cfg)
            if completed(row,variant,cfg):continue
            dest=result_path(row,variant);dest.mkdir(parents=True,exist_ok=True)
            with (dest/'prediction.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if retained(row):
                    write(dest/'receipt.json',{'complete':True,'labels_read':False,'status':'unavailable','reason':row['reason'],'configuration':cfg,'configuration_sha256':digest(cfg),'plan_sha256':sha256_file(OUT/'plan.json'),'condition_id':row['job']['id'],'source_group':row['job']['source_group'],'variant':variant,'seconds':0.});continue
                ep,cache=original_inputs(row);support_receipt=None
                if cfg['key']!='original':
                    fresh,cc,support_receipt=support_inputs(row,cfg['key'],cfg['support_seed'],cfg['track'])
                    if fresh is not None:ep,cache=fresh,cc
                    else:ep=dataclasses.replace(ep,support=[])
                a=adapter(cfg['kind'],cfg['basis_seed'])
                if cfg['lr'] is None:ep=dataclasses.replace(ep,support=[])
                outputs,_,metadata=run(a,cache,ep,lr=cfg['lr'] or BASE_LR,steps=cfg['steps'],mode=cfg.get('mode','similarity'),save_steps=(3,))
                baseline_config={'stage':'baseline','kind':'original','steps':0}
                baseline_name='B0_train' if stage=='E2_train' else 'B0'
                if not completed(row,baseline_name,baseline_config):seal_prediction(row,baseline_name,outputs[0],ep.targets,{'configuration':baseline_config,'status':'complete','seconds':0.,'steps':0})
                metadata.update(configuration=cfg,support_receipt_sha256=sha256_file(support_dir(row,cfg['key'],cfg['support_seed'],cfg['track'])/'receipt.json') if support_receipt is not None else None,spec=a.spec(),peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
                seal_prediction(row,variant,outputs[3],ep.targets,metadata);a.close()
        print('predicted expansion',stage,row['job']['id'],len(configurations),flush=True)
