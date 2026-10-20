"""Meaningful end-to-end checks for the full differentiable GEM integration."""
import json,time
import torch
from .runtime import ROOT,OUT,config,rows,load_episode,precision,write,source_binding
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import adapt_episode


def run(ident=None):
    precision();a=GEMAdapter(config())
    available=[r for r in rows() if (OUT/'inputs'/r['job']['id']/'receipt.json').exists()]
    if ident:available=[r for r in available if r['job']['id']==ident]
    chosen=None
    for row in available:
        ep,receipt=load_episode(row)
        if ep and ep['supports']:
            chosen=row;break
    if chosen is None:raise RuntimeError('Prepare at least one usable support episode first')
    params={n:(p.data_ptr(),p._version,p.requires_grad) for n,p in a.model.named_parameters()}
    t=time.monotonic();role=ep['final'];w=a.initial_weight()
    with torch.no_grad():
        native=a.native_raw(role)
        fresh=a.sample(role,None)
        zero=a.sample(role,w)
    difference=float((native['pred_x']-fresh['pred_x']).abs().max())
    zero_difference=float((fresh['pred_x']-zero['pred_x']).abs().max())
    if difference>1e-5 or zero_difference>1e-6:
        raise AssertionError(f'Native/zero identity failed: {difference}, {zero_difference}')
    with torch.no_grad():
        mesh0=a.reconstruct(role,w,full=True)
    assert mesh0['vertices_world'].shape[1]==10475
    loss,details=a.support_loss(ep,w,'similarity')
    g=torch.autograd.grad(loss,w)[0]
    assert torch.isfinite(g).all() and g.norm()>0
    gradient_norm=float(g.norm())
    # Independent accumulation must equal the aggregate of the same two supports.
    separate=[]
    for s in ep['supports']:
        single=dict(ep,supports=[s]);wi=a.initial_weight()
        li,_=a.support_loss(single,wi,'similarity')
        separate.append(torch.autograd.grad(li,wi)[0].detach())
    chunk_error=float((g-torch.stack(separate).mean(0)).abs().max())
    assert torch.allclose(g,torch.stack(separate).mean(0),atol=2e-5,rtol=2e-4)
    # A genuine second-order path, using only an engineering scalar here.
    a.basis=torch.nn.Parameter(a.basis.clone())
    cfg=dict(inner_steps=1,inner_lr=.001,inner_clip=None,loss_mode='similarity')
    wk,trace=adapt_episode(a,ep,cfg,meta=True)
    pred=a.reconstruct(role,wk,full=False,differentiable=True)
    scalar=pred['uv'].square().mean()/1e6
    outer=torch.autograd.grad(scalar,a.basis)[0]
    assert torch.isfinite(outer).all() and outer.norm()>0
    assert torch.equal(mesh0['root_world'],pred['root_world'])
    assert all((p.data_ptr(),p._version,p.requires_grad)==params[n] and p.grad is None
               for n,p in a.model.named_parameters())
    assert not a.initial_weight().count_nonzero()
    report=dict(passed=True,id=chosen['job']['id'],native_diffusion_max_abs=difference,
        zero_weight_max_abs=zero_difference,chunk_gradient_max_abs=chunk_error,
        gradient_norm=gradient_norm,meta_gradient_norm=float(outer.norm()),
        actual_sampling_steps=a.process.num_timesteps,vertices=10475,hidden_dimension=a.dimension,
        fast_parameters=w.numel(),frozen_parameters_unchanged=True,root_exact=True,
        frozen_denoiser_parameters=sum(p.numel() for p in a.network.denoiser.parameters()),
        frozen_model_parameters=sum(p.numel() for p in a.model.parameters()),
        labels_read=False,final_step_selection=False,source_files=source_binding(),
        peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,seconds=time.monotonic()-t,trace=trace)
    write(OUT/'debug/acceptance.json',report)
    print(json.dumps(report),flush=True);a.close()
