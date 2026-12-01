"""Finite high-order derivatives for native world-guidance acceleration norms.

The native norm value and first derivative are retained exactly. At zero the
norm has no classical Hessian; we use a zero higher-derivative convention.
For positive norms below 1e-6 m/s², denominator curvature is bounded. This is a
numerical policy for differentiating existing guidance, not another TTT loss.
"""

import types
import torch

CURVATURE_FLOOR_M_S2 = 1e-6


class FiniteCurvatureAccelerationNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        norm = torch.linalg.vector_norm(value, dim=2)
        ctx.save_for_backward(value, norm)
        return norm

    @staticmethod
    def backward(ctx, gradient):
        value, native_norm = ctx.saved_tensors
        stable_norm = value.square().sum(dim=2).clamp_min(CURVATURE_FLOOR_M_S2**2).sqrt()
        # Exact native denominator value, finite differentiable curvature.
        denominator = native_norm.detach() + (stable_norm - stable_norm.detach())
        positive = native_norm.detach() > 0
        denominator = torch.where(positive, denominator, torch.ones_like(denominator))
        unit = torch.where(
            positive.unsqueeze(2), value / denominator.unsqueeze(2), torch.zeros_like(value)
        )
        return gradient.unsqueeze(2) * unit


def _cell(value):
    return (lambda: value).__closure__[0]


def _replace_closure(function, name, value):
    if name not in function.__code__.co_freevars:
        raise ValueError("Unsupported native guidance closure: " + name)
    closure = tuple(
        _cell(value) if key == name else item
        for key, item in zip(function.__code__.co_freevars, function.__closure__)
    )
    result = types.FunctionType(
        function.__code__, function.__globals__, function.__name__, function.__defaults__, closure
    )
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def finite_curvature_world_guidance(native):
    """Return a scoped closure; never mutate upstream functions or global torch."""
    if native is None:
        return None
    members = dict(zip(native.__code__.co_freevars, native.__closure__))
    if "jitter_loss" not in members:
        raise ValueError("Unsupported native world guidance: jitter_loss missing")
    jitter = members["jitter_loss"].cell_contents

    def acceleration(joints, fps=30):
        value = (joints[2:] - 2 * joints[1:-1] + joints[:-2]) * (fps**2)
        return FiniteCurvatureAccelerationNorm.apply(value).mean(dim=-1)

    jitter = _replace_closure(jitter, "compute_acceleration", acceleration)
    return _replace_closure(native, "jitter_loss", jitter)
