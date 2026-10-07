"""Full-sampling, single-loss, per-video adaptation with optional fixed clipping."""
import time
import torch
from motionttt.ttt.geometry import recovery_loss, InvalidObservationGeometry


def adapt(adapter, cache, episode, cfg, meta=False):
    if episode.labels is not None:
        raise ValueError('Online/inner-loop body labels forbidden')
    weight = adapter.initial_weight()
    trace = []
    for step in range(cfg['inner_steps']):
        loss, details = recovery_loss(adapter, cache, episode, weight, cfg['loss_mode'], cfg['chunk_size'])
        gradient = torch.autograd.grad(loss, weight, create_graph=meta)[0]
        norm = gradient.norm()
        if not torch.isfinite(norm) or not torch.isfinite(loss):
            raise InvalidObservationGeometry('Nonfinite recovery loss/gradient')
        threshold = cfg['inner_clip']
        if threshold is not None:
            if threshold <= 0:
                raise ValueError('Positive predeclared clipping threshold required')
            gradient = gradient * (threshold / norm.clamp_min(1e-12)).clamp(max=1.)
        trace.append(dict(step=step+1, loss=float(loss.detach()), gradient_norm=float(norm.detach()),
                          weight_norm_before=float(weight.detach().norm()), support=details))
        weight = weight - cfg['inner_lr'] * gradient
        if not meta:
            weight = weight.detach().requires_grad_(True)
    return weight, trace


def predict(adapter, cache, episode, cfg, static=None):
    if episode.labels is not None:
        raise ValueError('Inference rejects labels')
    begin = time.perf_counter()
    base, _ = adapter.generate(cache['final'], adapter.initial_weight())
    try:
        if static is None:
            weight, trace = adapt(adapter, cache, episode, cfg)
        else:
            weight, trace = static.detach(), []
        result, _ = adapter.generate(cache['final'], weight)
        if not torch.isfinite(result.mesh_world).all():
            raise InvalidObservationGeometry('Nonfinite final mesh')
        if not torch.equal(base.root_world, result.root_world):
            raise RuntimeError('Frozen root changed')
        return base, result, dict(status='complete', trace=trace, weight_norm=float(weight.detach().norm()),
                                 seconds=time.perf_counter()-begin, labels_read=False,
                                 final_step=cfg['inner_steps'] if static is None else 0)
    except InvalidObservationGeometry as exc:
        return base, base, dict(status='fallback', reason=str(exc), labels_read=False,
                               seconds=time.perf_counter()-begin)
