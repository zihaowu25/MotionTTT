"""Project-owned functional fast states for independent motion episodes."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FastWeights = Mapping[str, Tensor]
_KEYS = ("gate", "value", "out")


def validate_fast_weights(weights: FastWeights, width: int | None = None) -> None:
    if set(weights) != set(_KEYS):
        raise ValueError("fast weights must contain exactly gate, value, out")
    gate, value, out = (weights[k] for k in _KEYS)
    if gate.ndim != 2 or value.shape != gate.shape or out.shape != (gate.shape[1], gate.shape[0]):
        raise ValueError("fast gate/value [D,F] and out [F,D] have incompatible shapes")
    if width is not None and gate.shape[0] != width:
        raise ValueError("fast weights disagree with encoder width")
    if not all(x.device == gate.device and x.dtype == gate.dtype for x in (value, out)):
        raise ValueError("fast weights must share a device and dtype")


def fast_forward(features: Tensor, weights: FastWeights) -> Tensor:
    validate_fast_weights(weights, features.shape[-1])
    return (F.silu(features @ weights["gate"]) * (features @ weights["value"])) @ weights["out"]


def clone_fast_weights(weights: FastWeights, *, detach: bool = False, requires_grad: bool | None = None) -> dict[str, Tensor]:
    """Clone storage per episode; preserve the initialization graph by default."""
    validate_fast_weights(weights)
    result = {}
    for name in _KEYS:
        value = weights[name].detach().clone() if detach else weights[name].clone()
        if requires_grad is not None:
            if value.is_leaf:
                value.requires_grad_(requires_grad)
            elif not requires_grad:
                raise ValueError("cannot disable gradients on a graph-preserving non-leaf clone; use detach=True")
            elif not value.requires_grad:
                value.requires_grad_(True)
        result[name] = value
    return result


def relative_weight_distance(weights: FastWeights, initialization: FastWeights, *, epsilon: float = 1e-8) -> Tensor:
    """Element-normalized trust penalty against fixed initialization values."""
    validate_fast_weights(weights)
    validate_fast_weights(initialization)
    count = sum(weights[k].numel() for k in _KEYS)
    numerator = sum((weights[k] - initialization[k].detach()).square().sum() for k in _KEYS) / count
    denominator = sum(initialization[k].detach().square().sum() for k in _KEYS) / count
    return numerator / denominator.clamp_min(epsilon)


def gradient_global_norm(gradients: tuple[Tensor, ...] | list[Tensor]) -> Tensor:
    if not gradients:
        raise ValueError("empty gradient list")
    return torch.stack([grad.square().sum() for grad in gradients]).sum().clamp_min(1e-24).sqrt()


def functional_update(loss: Tensor, weights: FastWeights, learning_rate: float | Tensor, *, create_graph: bool = False,
                      grad_clip: float | None = None, detach: bool | None = None,
                      diagnostics: dict | None = None) -> dict[str, Tensor]:
    """Differentiable SGD; test updates explicitly discard their previous graph."""
    validate_fast_weights(weights)
    if loss.ndim != 0:
        raise ValueError("inner loss must be a scalar")
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError("nonfinite inner loss")
    rate = torch.as_tensor(learning_rate, dtype=loss.dtype, device=loss.device)
    if rate.numel() != 1 or not bool(torch.isfinite(rate.detach())) or not bool(rate.detach() > 0):
        raise ValueError("inner learning rate must be a finite positive scalar")
    gradients = torch.autograd.grad(loss, tuple(weights[k] for k in _KEYS), create_graph=create_graph)
    if not all(bool(torch.isfinite(g.detach()).all()) for g in gradients):
        raise FloatingPointError("nonfinite inner gradient")
    norm = gradient_global_norm(gradients) if (grad_clip is not None or diagnostics is not None) else None
    if diagnostics is not None:
        diagnostics["gradient_norm"] = float(norm.detach())
    if grad_clip is not None:
        if grad_clip <= 0:
            raise ValueError("gradient clipping bound must be positive")
        scale = (float(grad_clip) / norm.clamp_min(1e-12)).clamp(max=1.0)
        gradients = tuple(g * scale for g in gradients)
    if diagnostics is not None:
        diagnostics["clipped_gradient_norm"] = float(gradient_global_norm(gradients).detach())
    should_detach = not create_graph if detach is None else detach
    if create_graph and should_detach:
        raise ValueError("full meta gradients require graph-preserving fast updates")
    updated = {k: weights[k] - rate * grad for k, grad in zip(_KEYS, gradients)}
    if should_detach:
        updated = {k: v.detach().requires_grad_(True) for k, v in updated.items()}
    return updated


class FastWeightMLP(nn.Module):
    """Three trainable initial matrices; inference never mutates these values."""
    def __init__(self, width: int = 256, hidden_width: int | None = None):
        super().__init__()
        hidden_width = width if hidden_width is None else hidden_width
        if width <= 0 or hidden_width <= 0:
            raise ValueError("MLP widths must be positive")
        self.gate = nn.Parameter(torch.empty(width, hidden_width))
        self.value = nn.Parameter(torch.empty(width, hidden_width))
        self.out = nn.Parameter(torch.empty(hidden_width, width))
        nn.init.xavier_uniform_(self.gate)
        nn.init.xavier_uniform_(self.value)
        nn.init.xavier_uniform_(self.out, gain=0.05)

    def initial_fast_weights(self, *, detach: bool = False) -> dict[str, Tensor]:
        return clone_fast_weights({k: getattr(self, k) for k in _KEYS}, detach=detach)

    def forward(self, features: Tensor, weights: FastWeights | None = None) -> Tensor:
        current = {k: getattr(self, k) for k in _KEYS} if weights is None else weights
        return fast_forward(features, current)
