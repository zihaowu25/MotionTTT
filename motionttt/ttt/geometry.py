"""One fixed-target 2D recovery loss; no body labels or teacher predictions."""
import torch
from motionttt.losses.observation_recovery import project_world
from .sampling import sample_support, decode_fixed_root

class InvalidObservationGeometry(ValueError):
    """Retain the condition and return its frozen prediction on inference."""

def recovery_residual(prediction, targets, anchors, target_mask, mode='similarity'):
    if mode not in ('full2d', 'translation', 'similarity'):
        raise ValueError('Unknown recovery objective')
    uv, _, legal = project_world(prediction.mesh_world, targets)
    mask = target_mask & targets.frame_valid[:,None]
    anchors = anchors & targets.frame_valid[:,None]
    if not mask.any() or (mask & anchors).any():
        raise InvalidObservationGeometry('Empty targets or targets reused as anchors')
    required = mask if mode == 'full2d' else mask | anchors
    if mode != 'full2d' and ((mask.any(-1)) & ~anchors.any(-1)).any():
        raise InvalidObservationGeometry('No visible anchors in a target frame')
    if (required & ~legal).any():
        raise InvalidObservationGeometry('A fixed target/anchor has an illegal projection')
    x = uv / targets.image_size[:,None,:]
    y = targets.uv / targets.image_size[:,None,:]
    scale = torch.ones(len(x), device=x.device)
    if mode == 'full2d':
        residual = x-y
    else:
        weights = torch.where(anchors, targets.confidence, torch.zeros_like(targets.confidence))
        weights = weights / weights.sum(-1,keepdim=True).clamp_min(1e-8)
        mx = (torch.where(anchors[...,None],x,torch.zeros_like(x))*weights[...,None]).sum(1,keepdim=True)
        my = (torch.where(anchors[...,None],y,torch.zeros_like(y))*weights[...,None]).sum(1,keepdim=True)
        dx, dy = x-mx, y-my
        if mode == 'similarity':
            var = (torch.where(anchors,dx.square().sum(-1),torch.zeros_like(weights))*weights).sum(-1)
            cov = (torch.where(anchors,(dx*dy).sum(-1),torch.zeros_like(weights))*weights).sum(-1)
            usable = (anchors.sum(-1)>=6) & (var>1e-8)
            scale = torch.where(usable,(cov/var.clamp_min(1e-8)).clamp_min(1e-6),scale)
        residual = dx*scale[:,None,None]-dy
    loss = (torch.sqrt(residual.square().sum(-1)+1e-6)-.001)[mask].mean()
    if not torch.isfinite(loss):
        raise InvalidObservationGeometry('Nonfinite observation loss')
    return loss, {'targets':int(mask.sum()),'anchors_min':int(anchors.sum(-1).min()),
                  'scale_min':float(scale.detach().min()),'scale_max':float(scale.detach().max())}

def recovery_loss(adapter, cache, episode, weight, mode='similarity', chunk_size=2):
    if episode.labels is not None:
        raise ValueError('Test-time loss rejects labeled episodes')
    if not episode.support:
        raise InvalidObservationGeometry('No support observations')
    if chunk_size < 1:
        raise ValueError('Chunk size must be positive')
    losses, diagnostics = [], []
    for start in range(0,len(episode.support),chunk_size):
        supports = episode.support[start:start+chunk_size]
        caches = [cache[f'support_{i}'] for i in range(start,start+len(supports))]
        samples = sample_support(adapter,caches,weight)
        for support, cc, sample in zip(supports,caches,samples):
            prediction = decode_fixed_root(adapter,cc,sample)
            loss,diag = recovery_residual(prediction,episode.targets,support.task.context.allowed,support.target_mask,mode)
            losses.append(loss);diagnostics.append(diag)
    return torch.stack(losses).mean(),diagnostics
