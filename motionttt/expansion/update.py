"""Fixed-step TTT and optional observable trust bounds; no label imports."""
import time,torch
from motionttt.ttt.geometry import recovery_loss,InvalidObservationGeometry
from motionttt.ttt.sampling import sample_support,decode_fixed_root
from motionttt.contracts import MotionPrediction
from .common import BASE_LR

def baseline(cache):
    c=cache['final'];world=c['baseline_mesh'];root=torch.einsum('n,tnc->tc',c['root_weights'],world)
    steps=torch.cat((torch.zeros_like(root[:1]),root[1:]-root[:-1]),0)
    return MotionPrediction(world-root[:,None],steps,root,world,None)

def rms(pred,ref,mask=None):
    x=(pred.centered_mesh-ref.centered_mesh).square()
    if mask is not None:
        if not mask.any():raise InvalidObservationGeometry('No reliable output bound domain')
        x=x[mask]
    return float(torch.sqrt(x.mean()).detach()*1000)

def support_rms(a,cache,ep,weight):
    caches=[cache[f'support_{i}'] for i in range(len(ep.support))]
    samples=sample_support(a,caches,weight);zero_samples=sample_support(a,caches,a.initial_weight());values=[]
    for i,(s,x) in enumerate(zip(ep.support,samples)):
        c=cache[f'support_{i}'];pred=decode_fixed_root(a,c,x)
        ref=decode_fixed_root(a,c,zero_samples[i]);values.append(rms(pred,ref,s.target_mask))
    return sum(values)/len(values)

def run(a,cache,ep,*,lr=BASE_LR,steps=3,mode='similarity',policy='sgd',clip=None,bound=None,save_steps=(0,1,3,5),meta=False):
    if ep.labels is not None:raise ValueError('TTT rejects labels')
    start=time.perf_counter();base,_=a.generate(cache['final'],a.initial_weight());outputs={0:base};weight=a.initial_weight();trace=[]
    try:
        if not ep.support:raise InvalidObservationGeometry('No support')
        for step in range(1,steps+1):
            loss,fit=recovery_loss(a,cache,ep,weight,mode,2)
            grad=torch.autograd.grad(loss,weight,create_graph=meta)[0]
            if not torch.isfinite(grad).all():raise InvalidObservationGeometry('Nonfinite gradient')
            raw=float(grad.detach().norm());factor=1.
            if policy=='clip':factor=min(1.,float(clip)/max(raw,1e-12))
            candidate=weight-lr*factor*grad;halvings=0;accepted=True
            if policy=='bound':
                if bound is None:raise ValueError('Train-only bound required')
                for halvings in range(5):
                    candidate=weight-lr*(.5**halvings)*grad
                    p,_=a.generate(cache['final'],candidate)
                    if rms(p,base,ep.O)<=bound:break
                else:candidate=weight;accepted=False
            weight=candidate if meta else candidate.detach().requires_grad_(True)
            trace.append({'step':step,'support_loss':float(loss.detach()),'gradient_norm':raw,'weight_norm':float(weight.detach().norm()),'fit':fit,'gradient_scale':factor,'halvings':halvings,'accepted':accepted})
            if step in save_steps or step==steps:
                p,_=a.generate(cache['final'],weight)
                if not torch.isfinite(p.mesh_world).all():raise InvalidObservationGeometry('Nonfinite motion')
                if not torch.equal(p.root_world,base.root_world):raise RuntimeError('Root changed')
                outputs[step]=p
        return outputs,weight,{'status':'complete','steps':steps,'seconds':time.perf_counter()-start,'trace':trace,'final_weight_norm':float(weight.detach().norm()),'labels_read':False}
    except InvalidObservationGeometry as exc:
        for step in save_steps:
            if step<=steps:outputs[step]=base
        outputs[steps]=base
        return outputs,a.initial_weight(),{'status':'fallback','reason':str(exc),'steps':steps,'trace':trace,'seconds':time.perf_counter()-start,'labels_read':False}
