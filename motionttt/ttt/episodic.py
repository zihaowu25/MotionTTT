"""Shared SGD inner loop. No label loader or backbone-specific representation."""

import torch


class AdaptationFailure(ValueError):
    pass


def restrict_recovery_observations(episode):
    """Immutable supervision view; leave all native RGB conditions unchanged.

    A detector may confidently extrapolate a joint beyond the image. Such a
    prediction can remain a native model condition, but cannot be a recovery
    label or a visible alignment anchor.
    """
    if episode.get("contains_labels") is not False:
        raise ValueError("Only label-free episodes can form an online view")
    uv = episode["target_uv"]
    size = episode["image_size"][:, None]
    legal = torch.isfinite(uv).all(-1) & torch.isfinite(episode["target_confidence"])
    legal &= (uv >= 0).all(-1) & (uv < size).all(-1)
    visible = episode["reliable_visible"] & legal
    result = dict(episode, reliable_visible=visible, supports=[])
    removed_targets = removed_anchors = 0
    for support in episode["supports"]:
        targets = support["target_mask"] & visible
        anchors = support["anchors"] & visible
        removed_targets += int((support["target_mask"] & ~targets).sum())
        removed_anchors += int((support["anchors"] & ~anchors).sum())
        result["supports"].append(dict(support, target_mask=targets, anchors=anchors))
    result["observation_view"] = dict(
        version="finite_in_frame_supervision_v2",
        removed_candidates=int((episode["reliable_visible"] & ~visible).sum()),
        removed_targets=removed_targets,
        removed_anchors=removed_anchors,
        native_conditions_modified=False,
    )
    return result


def adapt_episode(adapter, episode, cfg, meta=False, return_states=False):
    if episode.get("contains_labels") is not False:
        raise ValueError("Only explicitly label-free episodes are allowed")
    if not episode["supports"]:
        raise AdaptationFailure(episode.get("fallback_reason") or "No reliable support")
    weight, trace = adapter.initial_weight(), []
    states = [weight.detach().clone()] if return_states else None
    for step in range(cfg["inner_steps"]):
        loss, details = adapter.support_loss(episode, weight, cfg["loss_mode"])
        if not torch.isfinite(loss):
            raise AdaptationFailure("Nonfinite support objective")
        gradient = torch.autograd.grad(loss, weight, create_graph=meta)[0]
        norm = gradient.norm()
        if not torch.isfinite(norm):
            raise AdaptationFailure("Nonfinite support gradient")
        clip = cfg.get("inner_clip")
        if clip is not None:
            gradient = gradient * (float(clip) / norm.clamp_min(1e-12)).clamp(max=1.0)
        weight = weight - cfg["inner_lr"] * gradient
        trace.append(
            dict(
                step=step + 1,
                support_loss=float(loss.detach()),
                gradient_norm=float(norm.detach()),
                weight_norm=float(weight.detach().norm()),
                support=details,
            )
        )
        if not meta:
            weight = weight.detach().requires_grad_(True)
        if return_states:
            states.append(weight.detach().clone())
    return (weight, trace, states) if return_states else (weight, trace)
