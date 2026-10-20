"""Shared SGD inner loop. No label loader or backbone-specific representation."""
import torch


class AdaptationFailure(ValueError):
    pass


def adapt_episode(adapter, episode, cfg, meta=False, return_states=False):
    if episode.get('contains_labels') is not False:
        raise ValueError('Only explicitly label-free episodes are allowed')
    if not episode['supports']:
        raise AdaptationFailure(episode.get('fallback_reason') or 'No reliable support')
    weight, trace = adapter.initial_weight(), []
    states = [weight.detach().clone()] if return_states else None
    for step in range(cfg['inner_steps']):
        loss, details = adapter.support_loss(episode, weight, cfg['loss_mode'])
        if not torch.isfinite(loss):
            raise AdaptationFailure('Nonfinite support objective')
        gradient = torch.autograd.grad(loss, weight, create_graph=meta)[0]
        norm = gradient.norm()
        if not torch.isfinite(norm):
            raise AdaptationFailure('Nonfinite support gradient')
        clip = cfg.get('inner_clip')
        if clip is not None:
            gradient = gradient * (float(clip)/norm.clamp_min(1e-12)).clamp(max=1.)
        weight = weight - cfg['inner_lr'] * gradient
        trace.append(dict(step=step+1, support_loss=float(loss.detach()), gradient_norm=float(norm.detach()),
                          weight_norm=float(weight.detach().norm()), support=details))
        if not meta:
            weight = weight.detach().requires_grad_(True)
        if return_states:states.append(weight.detach().clone())
    return (weight, trace, states) if return_states else (weight, trace)
