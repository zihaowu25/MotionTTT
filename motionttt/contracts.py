"""Minimal contracts for data provenance and adaptation episodes.

This module intentionally defines interfaces only. It does not run a model or
create a self-supervised target from unobserved motion.
"""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ClipIdentity:
    dataset: str
    video_id: str
    person_id: str
    source_motion_id: str | None = None


@dataclass(frozen=True)
class AdaptationMasks:
    """Body-time masks; implementations must validate their relationships."""

    deployment_missing: Any  # H: genuinely unavailable to the predictor
    reliable_visible: Any  # O: visible after deployment_missing
    reserved_check: Any  # V: withheld throughout fast-weight updates
    recovery_target: Any  # M: synthetic target within O minus V


class MaskedMotionProvider(Protocol):
    """Return a proposal built solely from the observations allowed by a mask."""

    def reconstruct(self, observations: Any, allowed_mask: Any) -> Any:
        ...


class MotionAdapter(Protocol):
    """Apply video-specific fast weights to a masked backbone proposal."""

    def predict(self, proposal: Any, fast_weights: Any) -> Any:
        ...
