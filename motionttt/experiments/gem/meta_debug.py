"""Compare exact recomputed meta gradients with direct nested autograd."""
import time,json
import torch
from .runtime import OUT,rows,load_episode,config,precision,write,source_binding
from .offline import Geometry,Labels,outer_loss
from .training import recomputed_meta_gradient
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import adapt_episode


def run():
    precision();a=GEMAdapter(config());a.basis=torch.nn.Parameter(a.basis.clone())
    row=next(r for r in rows('train') if (OUT/'inputs'/r['job']['id']/'receipt.json').exists() and
        json.loads((OUT/'inputs'/r['job']['id']/'receipt.json').read_text())['status']=='ready')
    ep,receipt=load_episode(row);geometry=Geometry();labels=Labels(geometry);label=labels.load(row,ep,training=True)
    cfg=dict(inner_steps=1,inner_lr=.001,inner_clip=None,loss_mode='similarity')
    start=time.monotonic();w,trace=adapt_episode(a,ep,cfg,meta=True)
    pred=a.reconstruct(ep['final'],w,full=True,differentiable=True)
    loss=outer_loss(pred,label,geometry);reference_loss=float(loss.detach())
    direct=torch.autograd.grad(loss,a.basis)[0].detach()
    del loss,w,pred;torch.cuda.empty_cache()
    value,_,recomputed=recomputed_meta_gradient(a,ep,cfg,label,geometry)
    absolute=float((direct-recomputed).abs().max());relative=float((direct-recomputed).norm()/direct.norm().clamp_min(1e-12))
    if not torch.allclose(direct,recomputed,atol=2e-7,rtol=2e-3) or relative>.002:
        raise AssertionError(f'Meta-gradient mismatch {absolute}, {relative}')
    one_step_value=float(value)
    del direct,recomputed;torch.cuda.empty_cache()
    cfg['inner_steps']=3;torch.cuda.reset_peak_memory_stats();begin=time.monotonic()
    value,trace,gradient=recomputed_meta_gradient(a,ep,cfg,label,geometry)
    if not torch.isfinite(gradient).all() or gradient.norm()==0:raise AssertionError('Invalid three-step meta gradient')
    old=a.basis.detach().clone();optimizer=torch.optim.Adam([a.basis],lr=3e-4)
    a.basis.grad=gradient;torch.nn.utils.clip_grad_norm_([a.basis],1.);optimizer.step()
    change=float((a.basis.detach()-old).norm())
    if change==0:raise AssertionError('Outer optimizer did not update A')
    torch.save(dict(id=row['job']['id'],gradient_three_step=gradient.detach().cpu(),
                    cfg=cfg,basis=old.cpu(),outer_loss=value.cpu()),OUT/'debug/meta_reference.pt')
    result=dict(passed=True,id=row['job']['id'],direct_outer_loss=reference_loss,
        recomputed_one_step_outer_loss=one_step_value,three_step_outer_loss=float(value),one_step_gradient_max_abs=absolute,
        one_step_gradient_relative_l2=relative,three_step_gradient_norm=float(gradient.norm()),
        three_step_basis_change=change,three_step_seconds=time.monotonic()-begin,
        three_step_peak_gib=torch.cuda.max_memory_allocated()/1024**3,total_seconds=time.monotonic()-start,
        actual_inner_steps=3,actual_sampling_steps=50,full_second_order=True,
        method='exact reverse differentiation of SGD with recomputed Hessian-vector products',
        training_labels_only=True,trace=trace,source_files=source_binding())
    write(OUT/'debug/meta_recompute_acceptance.json',result);print(json.dumps(result),flush=True);a.close()
