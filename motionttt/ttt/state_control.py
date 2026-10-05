"""Shared motion-condition optimization control, with the same observation loss.

This control optimizes a state in metres, not network weights. It is reported
separately from TTT and preserves the frozen root/velocity condition.
"""
import torch,time
from .sampling import sample_support,decode_fixed_root
from .geometry import recovery_residual,InvalidObservationGeometry

def condition_cache(adapter,cache,delta):
    batch=cache['batch']
    raw={k:batch[k].clone() for k in ('lo6d_mesh_lift','lo6d_vel_lift','lo6d_root_lift','valid_frame')}
    for processor in reversed(adapter.process.prep.preprocessors):
        raw=processor._unapply_preprocessor(raw)
    roots=torch.einsum('n,tnc->tc',cache['root_weights'],delta)
    raw['lo6d_mesh_lift']=raw['lo6d_mesh_lift']+(delta-roots[:,None])[None]
    for processor in adapter.process.prep.preprocessors:
        raw=processor._apply_preprocessor(raw)
    new_batch=dict(batch,lo6d_mesh_lift=raw['lo6d_mesh_lift'])
    return dict(cache,batch=new_batch)

def optimize_condition(adapter,cache,episode,*,steps=3,lr=.1):
    start=time.perf_counter();base,_=adapter.generate(cache['final'],adapter.initial_weight())
    delta=torch.zeros_like(base.centered_mesh,requires_grad=True);trace=[]
    try:
        if not episode.support:raise InvalidObservationGeometry('No support observations')
        for step in range(steps):
            caches=[condition_cache(adapter,cache[f'support_{i}'],delta) for i in range(len(episode.support))]
            samples=sample_support(adapter,caches,None);losses=[]
            for support,cc,z in zip(episode.support,caches,samples):
                p=decode_fixed_root(adapter,cc,z);loss,_=recovery_residual(p,episode.targets,support.task.context.allowed,support.target_mask);losses.append(loss)
            loss=torch.stack(losses).mean();g=torch.autograd.grad(loss,delta)[0]
            if not torch.isfinite(g).all():raise InvalidObservationGeometry('Nonfinite condition gradient')
            trace.append({'step':step+1,'loss':float(loss.detach()),'gradient_norm':float(g.norm())});delta=(delta-lr*g).detach().requires_grad_(True)
        final=condition_cache(adapter,cache['final'],delta)
        # Original sample() prepares conditions under no_grad during deployment.
        # The updated state is finalized before this normal inference call.
        prediction,_=adapter.generate(final,adapter.initial_weight())
        assert torch.equal(prediction.root_world,base.root_world)
        return prediction,{'status':'complete','labels_read':False,'steps':steps,'trace':trace,'delta_norm_m':float(delta.norm()),'seconds':time.perf_counter()-start,'parameter_training':False}
    except InvalidObservationGeometry as exc:
        return base,{'status':'fallback','reason':str(exc),'labels_read':False,'seconds':time.perf_counter()-start,'parameter_training':False}
