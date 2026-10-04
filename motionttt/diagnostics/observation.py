"""Label-free objectives and output-space budget for fixed-checkpoint diagnostics."""
from dataclasses import replace
import torch
from motionttt.losses.observation_recovery import observation_recovery_score,self_supervised_loss
from motionttt.contracts import MotionPrediction
from motionttt.models.fast_weights import clone_fast_weights

def rms_change(pred,base):return (pred.centered_mesh-base.centered_mesh).square().sum(-1).mean().sqrt()

def state_prediction(base,delta,task,bound):
    # Apply identical declared root centering and total pose-amplitude bound.
    centered=base.centered_mesh+delta
    residual=centered-task.proposal.centered_mesh
    rw=task.context.root_weights.to(residual.dtype)
    residual=residual-torch.einsum('n,tnc->tc',rw,residual)[:,None]
    residual=residual*(bound/residual.abs().amax(1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
    centered=task.proposal.centered_mesh+residual
    return MotionPrediction(centered,base.root_step,base.root_world,centered+base.root_world[:,None],None)

def common_loss(pred,base,ep,cfg):
    obs=observation_recovery_score(pred,ep.targets,ep.A,cfg,anchor_mask=ep.A).total
    prior=.001*((pred.centered_mesh-base.centered_mesh)/.005).square().mean()
    return obs+prior,{'observation':obs,'output_prior':prior}

def recovery_loss(model,ep,W,W0,cfg):
    losses=[self_supervised_loss(model(s.task,W=W),ep.targets,ep.A,s.target_mask,W,W0,cfg).total for s in ep.support]
    return torch.stack(losses).mean()

def pseudo_loss(model,ep,W,target,masks):
    # target and masks are closed, stop-gradient inputs, no labels read here.
    values=[]
    for s,m in zip(ep.support,masks):
        if bool(m.any()):values.append(torch.linalg.vector_norm(model(s.task,W=W).centered_mesh-target.detach(),dim=-1)[m.detach()].mean())
    return torch.stack(values).mean() if values else sum(v.sum()*0 for v in W.values())

def weight_norm(g):return sum(v.square().sum() for v in g.values()).sqrt()

def weight_grads(loss,W,retain=False):
    keys=tuple(W);gg=torch.autograd.grad(loss,tuple(W.values()),retain_graph=retain,allow_unused=True)
    return {k:torch.zeros_like(W[k]) if g is None else g for k,g in zip(keys,gg)}

def budget_step(W,g,predict,previous,initial,budget_m,steps):
    """Map each direction to a shared RMS mesh step, then cap total displacement.

    Parameters and state coordinates have different units; no comparison of their
    raw gradient magnitudes is implied. Frozen predictions alone set the budget.
    """
    gn=weight_norm(g)
    if float(gn)<=1e-20:return clone_fast_weights(W,detach=True,requires_grad=True),{'step_scale':0.,'gradient_norm':float(gn)}
    direction={k:v/gn for k,v in g.items()};target=budget_m/steps
    with torch.no_grad():
        probe={k:W[k]-.01*direction[k] for k in W};move=float(rms_change(predict(probe),previous))
        scale=.01*target/max(move,1e-12);scale=min(scale,10000.)
        for attempt in range(18):
            candidate={k:W[k]-scale*direction[k] for k in W};pred=predict(candidate)
            step=float(rms_change(pred,previous));total=float(rms_change(pred,initial))
            if step<=target*1.02 and total<=budget_m*1.001:break
            scale*=min(.8,target/max(step,1e-12),budget_m/max(total,1e-12))
        else:candidate={k:W[k] for k in W};scale=0.
    return {k:v.detach().requires_grad_(True) for k,v in candidate.items()},{'step_scale':scale,'gradient_norm':float(gn)}


def geometry_change(pred,base,edges,timestamps):
    i,j=edges[:,0],edges[:,1]
    before=torch.linalg.vector_norm(base.centered_mesh[:,i]-base.centered_mesh[:,j],dim=-1)
    after=torch.linalg.vector_norm(pred.centered_mesh[:,i]-pred.centered_mesh[:,j],dim=-1)
    strain=(after-before).abs()/before.clamp_min(.005)
    delta=pred.centered_mesh-base.centered_mesh
    dt=(timestamps[1:]-timestamps[:-1]).to(delta.dtype)
    velocity=(delta[1:]-delta[:-1])/dt[:,None,None]
    acc=(velocity[1:]-velocity[:-1])/((dt[1:]+dt[:-1])/2)[:,None,None]
    return {'p95_local_edge_relative_change':float(torch.quantile(strain,.95)),'max_local_edge_relative_change':float(strain.max()),'mean_residual_acceleration_mm_s2':float(torch.linalg.vector_norm(acc,dim=-1).mean()*1000)}
