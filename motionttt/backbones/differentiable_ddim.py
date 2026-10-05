"""Restricted DDIM path with a graph, using the isolated upstream denoiser.

DDIM equations: Song et al., arXiv:2010.02502. Supports the verified x0,
non-forcing, zero-noise, eta=0, CFG=0 protocol only. Guidance retains the
upstream loss's explicit stop-gradient semantics; full_gradient=True tracks
its autograd Hessian, rather than silently detaching the entire correction.
"""
import torch

def differentiable_sample(adapter,cache,weight,*,full_guidance_gradient=True):
    process=adapter.process;batch=cache['batch'];length=batch['lo6d_mesh_lift'].shape[1]
    if process.forcing or process.prediction_type()!='x0':raise ValueError('Unsupported diffusion parameterization')
    schedule=torch.linspace(process.steps()-1,0,adapter.provider.steps+1).long()
    state=torch.zeros(1,length,1788,device=adapter.provider.device)
    guidance=adapter.provider.model.ws_guidance(batch,scale=list(adapter.provider.ws_guidance))
    with adapter.active(weight):
        cond=process.model.prepare_cond(adapter.clone_batch(batch),length)
        for current,next_step in zip(schedule[:-1],schedule[1:]):
            t=torch.full((1,),int(current),device=state.device,dtype=torch.long)
            clean=process(state,t,**cond)
            if guidance is not None:
                if not clean.requires_grad:clean=clean.requires_grad_(True)
                loss=guidance(clean,t)
                grad=torch.autograd.grad(loss,clean,create_graph=full_guidance_gradient,retain_graph=True)[0]
                if not full_guidance_gradient:grad=grad.detach()
                clean=clean-grad
            noise=process._recover_noise(state,clean,t)
            # Preserve the released sampler's recovery round trip and epsilon.
            clean=process._undiffuse(state,noise,t)
            alpha=process.alpha_bar()[next_step.to(state.device)]
            state=alpha.sqrt()*clean+(1-alpha).sqrt()*noise
    return state
