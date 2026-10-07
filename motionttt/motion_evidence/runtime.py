"""Immutable motion-difference experiment, sealed inference and train-only scaling."""
import json,time,fcntl,dataclasses
from pathlib import Path
import numpy as np,torch
from motionttt.expansion import common as legacy
from motionttt.expansion.common import ROOT,OLD,BASE_LR,BASIS_SEEDS,write,digest,sha256_file,adapter,retained,order
from motionttt.ttt.inputs import save_prediction
from motionttt.ttt.geometry import InvalidObservationGeometry
from .losses import loss,target_output_rms
OUT=ROOT/'assets/runs/motion_difference_v1'
MODES=('uv','uv_pairs','delta')

def plan(create=False):
    path=OUT/'plan.json'
    if not path.exists():
        if not create:raise RuntimeError('Protocol must be sealed first')
        p=legacy.load_plan()
        files=list(Path(__file__).parent.glob('*.py'))+[ROOT/'scripts/run_motion_difference.py']
        files+= [ROOT/'motionttt/ttt/sampling.py',ROOT/'motionttt/ttt/geometry.py',ROOT/'motionttt/backbones/diffusion_adapter.py']
        geometry={}
        for split in ('train_diagnostic','development'):
            seen=set();chosen=[]
            for row in sorted([r for r in p[split] if not retained(r)],key=lambda r:order(r['job']['source_group']+':'+r['job']['id'])):
                source=row['job']['source_group']
                if source not in seen:chosen.append(row);seen.add(source)
                if len(chosen)==6:break
            geometry[split]=chosen
        groups={}
        for r in p['train_diagnostic']:
            if not retained(r):groups.setdefault(r['job']['source_group'],[]).append(r)
        diagnostic=[min(rs,key=lambda r:order(r['job']['id'])) for _,rs in sorted(groups.items())]
        x={'version':'motion_difference_v1','date':'2026-10-07','prior_plan_sha256':sha256_file(legacy.OUT/'plan.json'),'source_files':{str(f.relative_to(ROOT)):sha256_file(f) for f in files},'train_diagnostic':p['train_diagnostic'],'development':p['development'],'geometry_cases':geometry,'offline_direction_cases':diagnostic,'basis_seeds':BASIS_SEEDS,'lag_frames':5,'full_support_sampling_steps':50,'full_generation_steps':50,'gradient_chain':'full guided DDIM 50 steps, not frozen replay','teacher':'fresh strict-FP32 frozen deployment B0 centered mesh; targets exclusively reliable support endpoints','modes':list(MODES),'steps':3,'lr_multipliers':[.3,1.,3.],'policies':['sgd','clip'],'development_reused_for_screening':True,'formal_unseen_test':False,'online_3D_labels':False,'promotion':p['promotion'],'teacher_controls':['zero_delta','shuffle_delta'],'output':'fixed final step; no label based checkpoint selection'}
        write(path,x)
    x=json.loads(path.read_text())
    for f,sha in x['source_files'].items():
        if sha256_file(ROOT/f)!=sha:raise RuntimeError('Source/config mismatch: '+f)
    assert sha256_file(legacy.OUT/'plan.json')==x['prior_plan_sha256']
    legacy.load_plan()
    return x

def inputs(row,geometry=False,device='cuda'):
    if not geometry:return legacy.original_inputs(row,device)
    from motionttt.data.episode_bank import load_episode_bank
    d=OUT/'geometry_inputs'/row['job']['id'];r=json.loads((d/'receipt.json').read_text())
    if r['status']!='ready':
        ep,c=legacy.original_inputs(row,device);return dataclasses.replace(ep,support=[]),c
    for k in ('bank','cache'):assert sha256_file(r[k])==r[k+'_sha256']
    ep,_=load_episode_bank(r['bank'],device);cc=torch.load(r['cache'],map_location=device,weights_only=True)
    assert not cc['contains_labels'] and ep.labels is None
    return ep,cc['caches']

def teacher(row,device='cuda'):
    name='B0_train' if row['job']['split']=='train' else 'B0'
    path=legacy.result_path(row,name)/'motion.npz';r=json.loads(path.with_name('receipt.json').read_text())
    assert not r['labels_read'] and sha256_file(path)==r['prediction_sha256']
    with np.load(path,allow_pickle=False) as z:return torch.tensor(z['centered_mesh'],device=device),r['prediction_sha256']

def run(a,cache,ep,target,lr,steps=3,mode='delta',policy='sgd',clip=None,save_steps=(0,3)):
    if ep.labels is not None:raise ValueError('Labels forbidden in deployment')
    start=time.perf_counter();base,_=a.generate(cache['final'],a.initial_weight());outputs={0:base};w=a.initial_weight();trace=[]
    if not torch.allclose(base.centered_mesh.detach(),target,rtol=0,atol=1e-6):raise RuntimeError('Teacher differs from fresh frozen deployment output')
    try:
        for step in range(1,steps+1):
            value,diag=loss(a,cache,ep,w,target,mode)
            grad=torch.autograd.grad(value,w)[0]
            if not torch.isfinite(grad).all():raise InvalidObservationGeometry('Nonfinite fast gradient')
            norm=float(grad.norm());scale=min(1.,clip/max(norm,1e-12)) if policy=='clip' else 1.
            w=(w-lr*scale*grad).detach().requires_grad_(True)
            trace.append({'step':step,'support_loss':float(value.detach()),'gradient_norm':norm,'weight_norm':float(w.detach().norm()),'clip_scale':scale,'diagnostics':diag})
            if step in save_steps or step==steps:
                p,_=a.generate(cache['final'],w)
                if not torch.isfinite(p.mesh_world).all():raise InvalidObservationGeometry('Nonfinite output')
                if not torch.equal(p.root_world,base.root_world):raise RuntimeError('Frozen root changed')
                outputs[step]=p
        post,_=loss(a,cache,ep,w,target,mode)
        return outputs,{'status':'complete','trace':trace,'final_support_loss':float(post.detach()),'final_weight_norm':float(w.detach().norm()),'seconds':time.perf_counter()-start,'labels_read':False}
    except InvalidObservationGeometry as exc:
        for k in save_steps:outputs[k]=base
        outputs[steps]=base
        return outputs,{'status':'fallback','reason':str(exc),'trace':trace,'seconds':time.perf_counter()-start,'labels_read':False}

def calibration_worker(rank,workers):
    for row in plan()['train_diagnostic'][rank::workers]:
        dest=OUT/'calibration/cases'/(row['job']['id']+'.json')
        if dest.exists():continue
        record={'id':row['job']['id'],'source_group':row['job']['source_group'],'labels_read':False,'variants':{}}
        if retained(row):write(dest,dict(record,status='unavailable'));continue
        ep,cache=inputs(row);t,sha=teacher(row);record['teacher_sha256']=sha
        for seed in BASIS_SEEDS:
            a=adapter('original',seed)
            for mode in MODES:
                try:
                    w=a.initial_weight();value,_=loss(a,cache,ep,w,t,mode);g=torch.autograd.grad(value,w)[0]
                    if not torch.isfinite(g).all():raise InvalidObservationGeometry('Nonfinite initial gradient')
                    change=target_output_rms(a,cache,ep,-BASE_LR*g)
                    record['variants'][f'{mode}_b{seed}']={'status':'ready','gradient_norm':float(g.norm()),'rms_mm':change,'loss':float(value.detach())}
                except InvalidObservationGeometry as e:record['variants'][f'{mode}_b{seed}']={'status':'fallback','reason':str(e)}
            a.close()
        write(dest,record);print('calibration',row['job']['id'],flush=True)

def summarize_calibration():
    p=plan();records=[json.loads((OUT/'calibration/cases'/(r['job']['id']+'.json')).read_text()) for r in p['train_diagnostic']];variants={}
    for seed in BASIS_SEEDS:
        ref=[r['variants'].get(f'uv_b{seed}',{}).get('rms_mm') for r in records];ref=[v for v in ref if v is not None and v>0];target=float(np.median(ref)) if ref else None
        for mode in MODES:
            vs=[r['variants'].get(f'{mode}_b{seed}',{}) for r in records];rs=[v['rms_mm'] for v in vs if v.get('rms_mm',0)>0];ns=[v['gradient_norm'] for v in vs if v.get('gradient_norm',0)>0]
            factor=target/float(np.median(rs)) if rs and target else None
            variants[f'{mode}_b{seed}']={'base_lr':BASE_LR,'calibrated_lr':BASE_LR*factor if factor else None,'factor':factor,'target_endpoint_rms_mm':target,'valid_conditions':len(rs),'clip_p95':float(np.quantile(ns,.95)) if ns else None}
    write(OUT/'calibration/summary.json',{'variants':variants,'train_only':True,'plan_sha256':sha256_file(OUT/'plan.json'),'scope':'Initial-step endpoint output-RMS matching, per basis, nonlinear verification recorded in training inference'})

def configs(stage):
    cal=json.loads((OUT/'calibration/summary.json').read_text())['variants'];result=[]
    rates=None if stage=='train' else json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers']
    for mode in MODES:
        for seed in BASIS_SEEDS:
            c=cal[f'{mode}_b{seed}'];mults=[.3,1.,3.] if stage=='train' else [rates[mode]]
            for m in mults:
                policies=['sgd'] if stage=='train' or mode=='uv' else ['sgd','clip']
                for policy in policies:result.append({'mode':mode,'basis_seed':seed,'multiplier':m,'lr':(c['calibrated_lr'] or BASE_LR)*m,'steps':3,'policy':policy,'clip':c['clip_p95'],'geometry':stage=='geometry'})
    if stage=='development':
        for mode in ('zero_delta','shuffle_delta'):
            c=cal['delta_b20261005'];result.append({'mode':mode,'basis_seed':20261005,'multiplier':rates['delta'],'lr':(c['calibrated_lr'] or BASE_LR)*rates['delta'],'steps':3,'policy':'sgd','clip':None,'geometry':False})
    if stage=='geometry':result=[c for c in result if c['mode'] in ('uv_pairs','delta') and c['policy']=='sgd' and c['basis_seed']==20261005]
    return result

def variant(cfg):return f"{cfg['mode']}_{cfg['policy']}_b{cfg['basis_seed']}_m{cfg['multiplier']}_"+('static' if cfg['geometry'] else 'capsule')

def inference_worker(stage,rank,workers):
    p=plan();rows=p['train_diagnostic'] if stage=='train' else p['geometry_cases']['development'] if stage=='geometry' else p['development']
    if stage!='train':assert json.loads((OUT/'engineering_review.json').read_text())['passed']
    configurations=configs(stage)
    for row in rows[rank::workers]:
        for cfg in configurations:
            name=variant(cfg);dest=OUT/'predictions'/row['job']['id']/name;rp=dest/'receipt.json'
            cfg={**cfg,'source_plan_sha256':sha256_file(OUT/'plan.json'),'split':stage}
            if rp.exists():
                r=json.loads(rp.read_text());assert r['configuration_sha256']==digest(cfg) and r['plan_sha256']==sha256_file(OUT/'plan.json')
                if r.get('prediction_sha256'):assert sha256_file(dest/'motion.npz')==r['prediction_sha256']
                continue
            meta={'configuration':cfg,'configuration_sha256':digest(cfg),'plan_sha256':sha256_file(OUT/'plan.json'),'teacher_source':'frozen deployed video only','id':row['job']['id'],'source_group':row['job']['source_group'],'labels_read':False}
            if retained(row):write(rp,dict(meta,complete=True,status='unavailable',reason=row['reason'],prediction_sha256=None));continue
            ep,cache=inputs(row,cfg['geometry']);target,tsha=teacher(row);a=adapter('original',cfg['basis_seed']);torch.cuda.reset_peak_memory_stats();outs,trace=run(a,cache,ep,target,cfg['lr'],mode=cfg['mode'],policy=cfg['policy'],clip=cfg['clip']);a.close()
            dest.mkdir(parents=True,exist_ok=True);save_prediction(dest/'motion.npz',outs[3],ep.targets,meta)
            write(rp,dict(meta,**trace,complete=True,teacher_prediction_sha256=tsha,prediction_sha256=sha256_file(dest/'motion.npz'),deployment_bank_sha256=row['bank_sha256'],deployment_cache_sha256=row['cache_sha256'],support_geometry_receipt_sha256=sha256_file(OUT/'geometry_inputs'/row['job']['id']/'receipt.json') if cfg['geometry'] else None,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30))
        print('sealed',stage,row['job']['id'],flush=True)
