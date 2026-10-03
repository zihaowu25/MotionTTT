"""Structured body/time hiding and closed, label-free model input creation."""
from dataclasses import replace
import torch
from torch import Tensor
from motionttt.contracts import ObservationBundle, PermittedContext

PROTOCOLS = ("released_2d_only", "released_feature_frame_drop", "rgb_occlusion", "rgb_local_occlusion", "synthetic_math")

def validate_allowed(obs: ObservationBundle, allowed: Tensor):
    if not isinstance(allowed, Tensor) or allowed.dtype != torch.bool or allowed.shape != obs.confidence.shape:
        raise ValueError("allowed must be bool [T,N]")
    if bool((allowed & ~obs.reliable_visible).any()):
        raise ValueError("Allowed measurements must have passed reliability screening")
    if bool((allowed & ~obs.frame_valid[:,None]).any()):
        raise ValueError("Allowed measurements include padding")

def sanitize_observations(obs: ObservationBundle, allowed: Tensor, protocol="released_feature_frame_drop"):
    """Remove evidence before any proposal computation; never retain original RGB paths."""
    obs.validate(); validate_allowed(obs, allowed)
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown missing-evidence protocol")
    uv = torch.where(allowed[...,None], obs.uv.detach(), torch.zeros_like(obs.uv))
    confidence = torch.where(allowed, obs.confidence.detach(), torch.zeros_like(obs.confidence))
    features = None if obs.features is None else obs.features.detach().clone()
    # Per-frame global features can contain any vertex. A partial permission mask
    # therefore clears the entire global feature; only the explicit 2D-only
    # ablation is allowed to retain global image features.
    feature_allowed = None
    if features is not None and protocol in ("rgb_occlusion", "rgb_local_occlusion") and obs.feature_allowed is not None:
        # The trusted RGB extractor has already erased structural M/V pixels.
        # Natural unreliable points are not an extra image occlusion. Any NEW
        # permission removal from this bundle still invalidates the full frame.
        newly_hidden = (obs.reliable_visible & ~allowed).any(-1)
        feature_allowed = obs.feature_allowed.detach() & ~newly_hidden & allowed.any(-1) & obs.frame_valid
        features[~feature_allowed] = 0
    elif features is not None and protocol != "released_2d_only":
        features[~allowed.all(-1)] = 0
    return replace(obs, uv=uv, confidence=confidence,
                   reliable_visible=allowed.detach().clone(), features=features,
                   rgb_paths=(), feature_allowed=feature_allowed).detached().validate()

def permitted_context(obs: ObservationBundle, allowed: Tensor, protocol="released_feature_frame_drop"):
    clean = sanitize_observations(obs, allowed, protocol)
    return PermittedContext(
        uv=clean.uv, confidence=clean.confidence, allowed=allowed.detach().clone(),
        K=clean.K, T_camera_from_world=clean.T_camera_from_world,
        image_size=clean.image_size, timestamps=clean.timestamps,
        frame_ids=clean.frame_ids, frame_valid=clean.frame_valid,
        root_weights=clean.root_weights, features=clean.features,
        joint_regressor=clean.joint_regressor,feature_allowed=clean.feature_allowed).detached().validate()

def assert_feature_permission(context: PermittedContext, protocol: str):
    context.validate()
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown protocol")
    if context.features is not None and protocol != "released_2d_only":
        permitted_frames = context.allowed.all(-1)
        if protocol in ("rgb_occlusion", "rgb_local_occlusion") and context.feature_allowed is not None:
            permitted_frames = context.feature_allowed
        if bool(torch.count_nonzero(context.features[~permitted_frames])):
            raise ValueError("Global feature leaks hidden body/time evidence")

def sample_structured_mask(available: Tensor, timestamps: Tensor, duration_seconds: float,
                           seed=0, body_parts: Tensor | None = None, mode="mixed",
                           min_context_points=4, min_target_points=1, max_attempts=32):
    """Sample a contiguous real-time block; body parts are fixed topology metadata."""
    if available.dtype != torch.bool or available.ndim != 2:
        raise ValueError("available must be bool [T,N]")
    if timestamps.shape != (available.shape[0],) or not torch.isfinite(timestamps).all():
        raise ValueError("Structured hiding requires verified finite timestamps")
    if duration_seconds <= 0:
        raise ValueError("Mask duration must be positive seconds")
    if mode not in ("mixed", "temporal", "body_time", "out_of_frame"):
        raise ValueError("Unknown structured hiding mode")
    if body_parts is not None:
        if body_parts.shape != (available.shape[1],) or body_parts.dtype not in (torch.int32, torch.int64):
            raise ValueError("body_parts must be fixed integer topology assignments [N]")
    if mode in ("body_time", "out_of_frame") and body_parts is None:
        raise ValueError("Body-pattern hiding requires a declared topology part map")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    real_rows = available.any(-1).nonzero().flatten().cpu()
    if not len(real_rows):
        raise ValueError("No reliable context")
    groups = None if body_parts is None else torch.unique(body_parts).cpu()
    for _ in range(max_attempts):
        start_index = int(real_rows[torch.randint(len(real_rows),(1,),generator=generator)].item())
        start_time = timestamps[start_index]
        temporal = (timestamps >= start_time) & (timestamps < start_time + duration_seconds)
        # Do not accept a truncated edge block while calling it a requested duration.
        positive_dt = timestamps[1:] - timestamps[:-1]
        positive_dt = positive_dt[positive_dt > 0]
        sample_dt = float(positive_dt.median()) if len(positive_dt) else 0.
        if float(timestamps[-1]-start_time)+sample_dt+1e-6 < duration_seconds:
            continue
        kind = mode
        if mode == "mixed":
            kind = "temporal" if groups is None or bool(torch.randint(2,(1,),generator=generator)) else "body_time"
        spatial = torch.ones(available.shape[1],dtype=torch.bool,device=available.device)
        if kind in ("body_time","out_of_frame"):
            group = groups[torch.randint(len(groups),(1,),generator=generator)].to(available.device)
            spatial = body_parts.to(available.device) == group
            if kind == "out_of_frame" and len(groups)>1:
                # This is a topology visibility-pattern simulation; it does not
                # claim that image geometry physically moved out of the frame.
                spatial |= body_parts.to(available.device) == groups[(groups == group.cpu()).nonzero().flatten()[0].item()-1].to(available.device)
        mask = available & temporal[:,None] & spatial[None,:]
        if int(mask.sum()) >= min_target_points and int((available & ~mask).sum()) >= min_context_points:
            return mask.detach()
    raise ValueError("No valid block with requested duration and sufficient context; use a longer real clip or shorter duration")
