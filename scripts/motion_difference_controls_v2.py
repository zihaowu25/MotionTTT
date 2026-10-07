"""Observed-only shuffle control; earlier global shuffle is quarantined."""
import json,dataclasses
from pathlib import Path
import numpy as np,torch
import motionttt.motion_evidence.runtime as runtime
from motionttt.motion_evidence.losses import masks,LAG
from motionttt.ttt.sampling import sample_support,decode_fixed_root
from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry
from motionttt.expansion.common import adapter,write,sha256_file,retained,digest
from motionttt.ttt.inputs import save_prediction
OUT=runtime.OUT
def loss(adapter,cache,ep,weight,teacher,mode='delta',chunk=2):
    if ep.labels is not None:raise ValueError('Online recovery rejects labeled episodes')
    if mode not in ('uv','uv_pairs','delta','zero_delta','shuffle_delta'):
        raise ValueError(mode)
    if not ep.support:raise InvalidObservationGeometry('No support')
    if teacher.requires_grad:raise ValueError('Teacher must be detached')
    targets=teacher[LAG:]-teacher[:-LAG]
    if mode=='zero_delta':targets=torch.zeros_like(targets)
    values=[];details=[]
    for start in range(0,len(ep.support),chunk):
        supports=ep.support[start:start+chunk]
        caches=[cache[f'support_{i}'] for i in range(start,start+len(supports))]
        samples=sample_support(adapter,caches,weight)
        for s,c,x in zip(supports,caches,samples):
            original,pairs,endpoints=masks(ep,s)
            pred=decode_fixed_root(adapter,c,x)
            if mode in ('uv','uv_pairs'):
                target=original if mode=='uv' else endpoints
                value,diag=recovery_residual(pred,ep.targets,s.task.context.allowed,target,'similarity')
            else:
                if not pairs.any():raise InvalidObservationGeometry('No reliable masked lag5 pairs')
                target=targets
                if mode=='shuffle_delta':
                    observed=pairs.detach().cpu().numpy()
                    mapping=np.broadcast_to(np.arange(len(targets))[:,None],observed.shape).copy()
                    for joint in range(pairs.shape[1]):
                        indices=np.flatnonzero(observed[:,joint])
                        if len(indices)>1:
                            generator=torch.Generator(device='cpu').manual_seed(20261007+joint)
                            permutation=torch.randperm(len(indices),generator=generator).numpy()
                            mapping[indices,joint]=indices[permutation]
                    indices=torch.as_tensor(mapping,device=targets.device)
                    target=torch.gather(targets,0,indices[:,:,None].expand(-1,-1,3))
                residual=(pred.centered_mesh[LAG:]-pred.centered_mesh[:-LAG])-target
                value=(torch.sqrt(residual.square().sum(-1)+1e-6)-.001)[pairs].mean()
                diag={'pairs':int(pairs.sum()),'endpoints':int(endpoints.sum()),'units':'meters','lag_frames':LAG}
            if not torch.isfinite(value):raise InvalidObservationGeometry('Nonfinite recovery loss')
            values.append(value);details.append(diag)
    return torch.stack(values).mean(),details

def worker(rank,workers):
    p=runtime.plan();cal=json.loads((OUT/'calibration/summary.json').read_text())['variants']['delta_b20261005'];mult=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers']['delta'];name=f'shuffle_observed_v2_sgd_b20261005_m{mult}_capsule'
    cfg={'mode':'shuffle_delta','basis_seed':20261005,'steps':3,'lr':cal['calibrated_lr']*mult,'multiplier':mult,'split':'development_controls_v2','shuffle_domain':'within reliable masked lag5 pairs per vertex','source_sha256':sha256_file(Path(__file__)),'original_global_shuffle_quarantined':True};runtime.loss=loss
    for row in p['development'][rank::workers]:
        dest=OUT/'predictions'/row['job']['id']/name;rp=dest/'receipt.json'
        if rp.exists():assert json.loads(rp.read_text())['configuration_sha256']==digest(cfg);continue
        ep,cache=runtime.inputs(row);teacher,tsha=runtime.teacher(row);a=adapter()
        if row is p['development'][rank]:
            w=a.initial_weight();v,_=loss(a,cache,ep,w,teacher,'shuffle_delta');perturbed=teacher.clone();perturbed[~ep.O]+=100;v2,_=loss(a,cache,ep,w,perturbed,'shuffle_delta');assert torch.allclose(v,v2,rtol=1e-6,atol=1e-7)
        outs,trace=runtime.run(a,cache,ep,teacher,cfg['lr'],mode='shuffle_delta');a.close();dest.mkdir(parents=True,exist_ok=True);save_prediction(dest/'motion.npz',outs[3],ep.targets,{'labels_read':False,'configuration':cfg});write(rp,{**trace,'complete':True,'configuration':cfg,'configuration_sha256':digest(cfg),'plan_sha256':sha256_file(OUT/'plan.json'),'prediction_sha256':sha256_file(dest/'motion.npz'),'teacher_prediction_sha256':tsha,'teacher_unobserved_perturbation_invariance':True})

def evaluate():
    from motionttt.data.clip_dataset import load_motion_labels
    from motionttt.losses.observation_recovery import project_world
    from motionttt.observations.raster_occlusion import load_mask,points_in_raster
    from motionttt.expansion.evaluate import metric
    from motionttt.expansion.selection import compare
    from motionttt.expansion.common import OLD
    p=runtime.plan();mult=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers']['delta'];name=f'shuffle_observed_v2_sgd_b20261005_m{mult}_capsule';delta=f'delta_sgd_b20261005_m{mult}_capsule';lookup={r['id']:r for r in json.loads((OUT/'evaluation/development/records.json').read_text())};labels=json.loads((OLD/'offline_labels.json').read_text());records=[]
    for row in p['development']:
        ep,_=runtime.inputs(row,device='cpu');entry=labels[row['job']['row']['candidate_id']];assert sha256_file(entry['labels'])==entry['labels_sha256'];lab=load_motion_labels(entry['labels'],ep.targets.frame_ids);uv,_,legal=project_world(lab.mesh_world,ep.targets);valid=lab.label_valid&ep.targets.frame_valid[:,None];hidden=(points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&valid).numpy();visible=(ep.O&valid).numpy();rp=OUT/'predictions'/row['job']['id']/name/'receipt.json';rc=json.loads(rp.read_text());assert not rc['labels_read'] and rc['complete'] and sha256_file(rp.parent/'motion.npz')==rc['prediction_sha256']
        with np.load(rp.parent/'motion.npz',allow_pickle=False) as z:m=metric(z['centered_mesh'],z['mesh_world'],z['root_world'],ep,lab,hidden,visible,row['metadata']['deployment'])
        m.update(status=rc['status'],seconds=rc['seconds']);r=lookup[row['job']['id']];r['metrics'][name]=m;records.append(r)
    write(OUT/'evaluation/development/observed_shuffle_v2.json',{'comparison':compare(records,[delta],name),'records':records,'global_shuffle_quarantined':True,'source_sha256':sha256_file(Path(__file__)),'main_delta_prediction_unchanged':True})
