"""Meaningful deployment checks; do not load body annotations."""
import json,dataclasses
from pathlib import Path
from unittest.mock import patch
import torch
from .runtime import *
from .losses import loss,masks
from motionttt.ttt.geometry import recovery_loss

def verify():
    p=plan();row=next(r for r in p['train_diagnostic'] if not retained(r));ep,cache=inputs(row);target,tsha=teacher(row);a=adapter();w=a.initial_weight()
    frozen_parameters=list(a.provider.model.cs_model.parameters())+list(a.provider.model.ws_model.parameters())
    parameters=[v.detach().clone() for v in frozen_parameters]
    assert all(not v.requires_grad for v in frozen_parameters)
    base,_=a.generate(cache['final'],w);assert torch.allclose(base.centered_mesh,target,rtol=0,atol=1e-6)
    old,_=recovery_loss(a,cache,ep,w,'similarity',2);go=torch.autograd.grad(old,w)[0]
    new,_=loss(a,cache,ep,w,target,'uv',2);gn=torch.autograd.grad(new,w)[0]
    assert torch.allclose(old,new,rtol=1e-6,atol=1e-7) and torch.allclose(go,gn,rtol=1e-4,atol=1e-6)
    full,details=loss(a,cache,ep,w,target,'delta',2);gf=torch.autograd.grad(full,w)[0]
    chunk,_=loss(a,cache,ep,w,target,'delta',1);gc=torch.autograd.grad(chunk,w)[0]
    assert torch.allclose(full,chunk,rtol=1e-4,atol=1e-6)
    grad_rel=float((gf-gc).norm()/gf.norm().clamp_min(1e-12));assert grad_rel<1e-3
    perturbed=target.clone();perturbed[~ep.O]+=100
    v,_=loss(a,cache,ep,w,perturbed,'delta');assert torch.allclose(v,full,rtol=1e-6,atol=1e-7)
    shifted,_=loss(a,cache,ep,w,target+torch.tensor([.25,-.125,.5],device=target.device),'delta');assert torch.allclose(shifted,full,rtol=1e-5,atol=1e-7)
    for s in ep.support:
        _,pairs,ends=masks(ep,s);assert pairs.any() and not (ends&~ep.O).any()
    # Deliberately fail the offline body loader while exercising the online path.
    with patch('motionttt.data.clip_dataset.load_motion_labels',side_effect=RuntimeError('Labels forbidden during online check')):
        outs,trace=run(a,cache,ep,target,BASE_LR,steps=1,mode='delta',save_steps=(0,1))
        assert trace['status']=='complete' and not trace['labels_read']
    assert torch.equal(outs[1].root_world,base.root_world)
    assert all(torch.equal(x,y.detach()) for x,y in zip(parameters,frozen_parameters))
    second=a.initial_weight();assert not second.detach().any()
    assert torch.equal(a.generate(cache['final'],second)[0].centered_mesh,base.centered_mesh)
    r={'passed':True,'condition_id':row['job']['id'],'source_plan_sha256':sha256_file(OUT/'plan.json'),'zero_behavior_verified':True,'frozen_parameter_identity':True,'cross_video_reset':True,'root_identity':True,'labels_disabled_online':True,'teacher_unobserved_perturbation_invariance':True,'constant_teacher_offset_invariance':True,'chunk_gradient_relative_error':grad_rel,'UV_prior_loss_and_gradient_match':True,'support_pair_counts':details,'teacher_sha256':tsha,'full_gradient_steps':50}
    a.close();write(OUT/'engineering_review.json',r);print(json.dumps(r,indent=2))
