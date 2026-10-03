"""Fixed observation screening, independent of adaptation parameters."""
from dataclasses import dataclass
import torch
from torch import Tensor
from motionttt.contracts import ObservationBundle

@dataclass(frozen=True)
class ReliabilityConfig:
    min_confidence: float = 0.1
    max_speed_pixels_per_second: float | None = None
    allow_diagnostic_visibility: bool = False

def reliable_mask(observations: ObservationBundle, config=None,
                  independent_mask: Tensor | None = None) -> Tensor:
    config = config or ReliabilityConfig()
    observations.validate()
    if not 0 <= config.min_confidence <= 1:
        raise ValueError("min_confidence must be normalized to [0,1]")
    metadata = observations.metadata or {}
    source = metadata.get("reliability_source")
    is_math = metadata.get("protocol") == "synthetic_math"
    diagnostic = bool(metadata.get("reliability_is_diagnostic"))
    if not is_math and not config.allow_diagnostic_visibility and (diagnostic or (independent_mask is None and not source)):
        raise ValueError("Independent visibility provenance required; opt into diagnostic visibility explicitly")
    mask = observations.reliable_visible.detach().clone()
    if independent_mask is not None:
        if independent_mask.shape != mask.shape or independent_mask.dtype != torch.bool:
            raise ValueError("Independent visibility mask must be bool [T,N]")
        mask &= independent_mask.detach()
    uv = observations.uv.detach()
    confidence = observations.confidence.detach()
    width, height = observations.image_size.detach().unbind(-1)
    finite = torch.isfinite(uv).all(-1)
    inside = (uv[...,0] >= 0) & (uv[...,0] < width[:,None]) & (uv[...,1] >= 0) & (uv[...,1] < height[:,None])
    mask &= observations.frame_valid[:,None] & finite & inside & (confidence >= config.min_confidence)
    if config.max_speed_pixels_per_second is not None:
        if config.max_speed_pixels_per_second <= 0:
            raise ValueError("Speed-screen threshold must be positive")
        dt = observations.timestamps[1:] - observations.timestamps[:-1]
        adjacent = observations.frame_valid[1:] & observations.frame_valid[:-1]
        adjacent &= (observations.frame_ids[1:] - observations.frame_ids[:-1]) == 1
        valid = mask[1:] & mask[:-1] & adjacent[:,None] & (dt > 0)[:,None]
        safe_uv = torch.where(mask[...,None], uv, torch.zeros_like(uv))
        speed = torch.linalg.vector_norm(safe_uv[1:] - safe_uv[:-1], dim=-1) / torch.where(dt > 0, dt, torch.ones_like(dt))[:,None]
        rejected = valid & (speed > config.max_speed_pixels_per_second)
        # Fixed independent temporal screen; do not learn confidence to lower loss.
        mask[1:] &= ~rejected
        mask[:-1] &= ~rejected
    return mask.detach()
