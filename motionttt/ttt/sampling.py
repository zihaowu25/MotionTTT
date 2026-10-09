"""Full DDIM with batched denoising and independent per-video guidance.

Upstream guidance explicitly detaches pose/root in its reprojection term.
Those detaches are preserved; the remaining guidance graph is differentiated.
Computing guidance independently prevents batch seams in its temporal jitter.
"""
import torch
from .guidance import finite_curvature_world_guidance

def sample_support(adapter, caches, weight):
    if not caches:
        raise ValueError('Empty sampling batch')
    process = adapter.process
    if process.forcing or process.prediction_type() != 'x0':
        raise ValueError('Only non-forcing x0 DDIM is supported')
    lengths = [c['batch']['lo6d_mesh_lift'].shape[1] for c in caches]
    if len(set(lengths)) != 1:
        raise ValueError('Group equal-length videos, or accumulate microchunks')
    keys = set(caches[0]['batch'])
    if any(set(c['batch']) != keys for c in caches):
        raise ValueError('Condition contracts differ')
    batch = {k: torch.cat([c['batch'][k] for c in caches], 0) for k in keys}
    guidance = [finite_curvature_world_guidance(adapter.provider.model.ws_guidance(c['batch'], scale=list(adapter.provider.ws_guidance))) for c in caches]
    length = lengths[0]
    state = torch.zeros(len(caches), length, 1788, device=adapter.provider.device)
    schedule = torch.linspace(process.steps()-1, 0, adapter.provider.steps+1).long()
    with adapter.active(weight):
        cond = process.model.prepare_cond(adapter.clone_batch(batch), length)
        for current, next_step in zip(schedule[:-1], schedule[1:]):
            t = torch.full((len(caches),), int(current), device=state.device, dtype=torch.long)
            clean = process(state, t, **cond)
            if any(g is not None for g in guidance):
                if not clean.requires_grad:
                    clean.requires_grad_(True)
                # Sum per-item original losses: neither divide the upstream gradient
                # by batch size nor flatten unrelated videos into one trajectory.
                loss = sum(g(clean[i:i+1], t[i:i+1]) for i,g in enumerate(guidance) if g is not None)
                grad = torch.autograd.grad(loss, clean, create_graph=True, retain_graph=True)[0]
                clean = clean-grad
            noise = process._recover_noise(state, clean, t)
            clean = process._undiffuse(state, noise, t)
            alpha = process.alpha_bar()[next_step.to(state.device)]
            state = alpha.sqrt()*clean + (1-alpha).sqrt()*noise
    return [state[i:i+1] for i in range(len(caches))]

def decode_fixed_root(adapter, cache, sample):
    from motionttt.contracts import MotionPrediction
    pred = adapter.decode(sample, cache['batch'], cache['root_weights'], True)
    roots = torch.einsum('n,tnc->tc', cache['root_weights'], cache['baseline_mesh'])
    steps = torch.cat((torch.zeros_like(roots[:1]), roots[1:]-roots[:-1]), 0)
    return MotionPrediction(pred.centered_mesh, steps, roots, pred.centered_mesh+roots[:,None], None)
