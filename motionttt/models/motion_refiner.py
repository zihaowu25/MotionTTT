"""Bounded mesh and displacement correction with explicit independent fast state."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping
import torch
from torch import Tensor, nn
from motionttt.contracts import MaskedTask, MotionPrediction
from .motion_encoder import MotionEncoder
from .fast_weights import FastWeightMLP


@dataclass(frozen=True)
class AdapterConfig:
    num_vertices: int = 595
    width: int = 256
    hidden_width: int | None = None
    feature_dim: int = 0
    pose_bound: float = 0.05
    step_bound: float = 0.01
    temporal_layers: int = 2
    output_gate_init: float = 0.01
    root_policy: str = "legacy"
    root_delta_bound: float = 0.005

    def validate(self):
        if self.num_vertices <= 0 or self.width <= 0 or (self.hidden_width is not None and self.hidden_width <= 0):
            raise ValueError("Model dimensions must be positive")
        if self.feature_dim < 0 or self.temporal_layers < 0:
            raise ValueError("Feature dimension and layer count cannot be negative")
        if not math.isfinite(self.pose_bound) or not math.isfinite(self.step_bound) or self.pose_bound <= 0 or self.step_bound <= 0:
            raise ValueError("Residual bounds must be finite and positive")
        if self.root_policy not in ("legacy", "frozen", "bounded"):
            raise ValueError("Unknown root policy")
        if not math.isfinite(self.root_delta_bound) or self.root_delta_bound <= 0:
            raise ValueError("Root displacement bound must be finite and positive")
        if not 0 < self.output_gate_init < 1:
            raise ValueError("Output gate must initialize strictly between zero and one")
        return self


class MotionRefiner(nn.Module):
    def __init__(self, config: AdapterConfig | dict | None = None, vertex_to_part: Tensor | None = None):
        super().__init__()
        self.config = AdapterConfig(**config) if isinstance(config, dict) else (config or AdapterConfig())
        self.config.validate()
        cfg = self.config
        self.encoder = MotionEncoder(cfg.num_vertices, cfg.width, cfg.feature_dim, cfg.temporal_layers, vertex_to_part)
        self.fast = FastWeightMLP(cfg.width, cfg.hidden_width)
        self.mesh_head = nn.Linear(cfg.width, 3)
        self.step_head = nn.Linear(cfg.width, 3)
        for head in (self.mesh_head, self.step_head):
            nn.init.xavier_uniform_(head.weight, gain=0.1)
            nn.init.zeros_(head.bias)
        self.output_gate_logit = nn.Parameter(torch.tensor(math.log(cfg.output_gate_init / (1 - cfg.output_gate_init))))

    def initial_fast_weights(self, *, detach: bool = False) -> dict[str, Tensor]:
        return self.fast.initial_fast_weights(detach=detach)

    def forward(self, task: MaskedTask, W: Mapping[str, Tensor] | None = None) -> MotionPrediction:
        h = self.encoder(task)
        refined = h + self.fast(h, W)
        gate = torch.sigmoid(self.output_gate_logit)
        raw_pose = gate * self.mesh_head(refined)
        raw_step = gate * self.step_head(refined.mean(dim=1))
        delta_pose = self.config.pose_bound * torch.tanh(raw_pose)
        # One common scale after recentering preserves root zero even for a
        # regressor containing negative weights, and enforces the stated bound.
        root_weights = task.context.root_weights.detach().to(delta_pose.dtype)
        if root_weights.shape != (delta_pose.shape[1],) or not bool(torch.isfinite(root_weights).all()) or not torch.allclose(root_weights.sum(), root_weights.new_tensor(1.), atol=1e-4):
            raise ValueError("Declared root_weights must be finite [N] and sum to one")
        delta_pose = delta_pose - torch.einsum("n,tnc->tc", root_weights, delta_pose)[:, None, :]
        extent = delta_pose.abs().amax(dim=1, keepdim=True)
        scale = (self.config.pose_bound / extent.clamp_min(1e-12)).clamp(max=1.0)
        delta_pose = delta_pose * scale
        valid = task.context.frame_valid.detach()
        delta_pose = torch.where(valid[:, None, None], delta_pose, torch.zeros_like(delta_pose))
        delta_step = self.config.step_bound * torch.tanh(raw_step)
        delta_step = torch.cat((torch.zeros_like(delta_step[:1]), delta_step[1:]), dim=0)
        delta_step = torch.where(valid[:, None], delta_step, torch.zeros_like(delta_step))
        if self.config.root_policy == "frozen":
            delta_step = delta_step * 0
        elif self.config.root_policy == "bounded":
            # Bound accumulated offsets, rather than each interval independently.
            bound = self.config.root_delta_bound
            offsets = bound * torch.tanh(delta_step.cumsum(0) / bound)
            # Padding cannot create a displacement discontinuity.
            offsets = torch.cumsum(torch.where(valid[:, None],
                torch.cat((offsets[:1], offsets[1:] - offsets[:-1]), 0),
                torch.zeros_like(offsets)), 0)
            delta_step = torch.cat((torch.zeros_like(offsets[:1]), offsets[1:] - offsets[:-1]), 0)
        centered = task.proposal.centered_mesh + delta_pose
        steps = task.proposal.root_step + delta_step
        steps = torch.where(valid[:, None], steps, torch.zeros_like(steps))
        steps = torch.cat((torch.zeros_like(steps[:1]), steps[1:]), dim=0)
        roots = task.proposal.root0[None, :] + steps.cumsum(0)
        mesh = centered + roots[:, None, :]
        joints = None
        if task.context.joint_regressor is not None:
            regressor = task.context.joint_regressor.detach().to(mesh.dtype)
            if regressor.ndim != 2 or regressor.shape[1] != mesh.shape[1] or not bool(torch.isfinite(regressor).all()):
                raise ValueError("joint_regressor must be finite [J,N]")
            joints = torch.einsum("jn,tnc->tjc", regressor, mesh)
        return MotionPrediction(centered, steps, roots, mesh, joints)
