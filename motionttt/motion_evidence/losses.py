"""Deployment-only single recovery objectives over full guided support sampling."""
import torch
from motionttt.ttt.sampling import sample_support,decode_fixed_root
from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry

LAG=5

def masks(ep,support):
    reliable=ep.O & ep.targets.frame_valid[:,None]
    original=support.target_mask & reliable
    if not torch.equal(original,support.target_mask):
        raise InvalidObservationGeometry('Support target outside reliable deployment observations')
    ids=ep.targets.frame_ids
    aligned=(ids[LAG:]-ids[:-LAG])==LAG
    pairs=original[:-LAG] & original[LAG:] & aligned[:,None]
    endpoints=torch.zeros_like(original)
    endpoints[:-LAG]|=pairs;endpoints[LAG:]|=pairs
    return original,pairs,endpoints

def loss(adapter,cache,ep,weight,teacher,mode='delta',chunk=2):
    if ep.labels is not None:raise ValueError('Online recovery rejects labeled episodes')
    if mode not in ('uv','uv_pairs','delta','zero_delta','shuffle_delta'):
        raise ValueError(mode)
    if not ep.support:raise InvalidObservationGeometry('No support')
    if teacher.requires_grad:raise ValueError('Teacher must be detached')
    targets=teacher[LAG:]-teacher[:-LAG]
    if mode=='zero_delta':targets=torch.zeros_like(targets)
    if mode=='shuffle_delta':
        gen=torch.Generator(device='cpu').manual_seed(20261007)
        targets=targets[torch.randperm(len(targets),generator=gen).to(targets.device)]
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
                residual=(pred.centered_mesh[LAG:]-pred.centered_mesh[:-LAG])-targets
                value=(torch.sqrt(residual.square().sum(-1)+1e-6)-.001)[pairs].mean()
                diag={'pairs':int(pairs.sum()),'endpoints':int(endpoints.sum()),'units':'meters','lag_frames':LAG}
            if not torch.isfinite(value):raise InvalidObservationGeometry('Nonfinite recovery loss')
            values.append(value);details.append(diag)
    return torch.stack(values).mean(),details

def target_output_rms(adapter,cache,ep,weight):
    samples=sample_support(adapter,[cache[f'support_{i}'] for i in range(len(ep.support))],weight)
    zero=sample_support(adapter,[cache[f'support_{i}'] for i in range(len(ep.support))],adapter.initial_weight())
    values=[]
    for s,c,x,z in zip(ep.support,[cache[f'support_{i}'] for i in range(len(ep.support))],samples,zero):
        _,_,target=masks(ep,s)
        if not target.any():raise InvalidObservationGeometry('No endpoint domain for output calibration')
        p=decode_fixed_root(adapter,c,x);b=decode_fixed_root(adapter,c,z)
        values.append(float((p.centered_mesh-b.centered_mesh)[target].square().mean().sqrt().detach()*1000))
    return sum(values)/len(values)
