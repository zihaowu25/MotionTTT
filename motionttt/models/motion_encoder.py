"""Body and noncausal local time context from permitted evidence only."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from motionttt.contracts import MaskedTask


class TemporalContextLayer(nn.Module):
    """Three temporal taps; never connect padding or discontinuous source frames."""
    def __init__(self, width: int):
        super().__init__()
        self.previous = nn.Linear(width, width, bias=False)
        self.current = nn.Linear(width, width)
        self.following = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, values: Tensor, pair_valid: Tensor, frame_valid: Tensor) -> Tensor:
        prev = torch.cat((torch.zeros_like(values[:1]), values[:-1]), 0)
        following = torch.cat((values[1:], torch.zeros_like(values[:1])), 0)
        prev_valid = torch.cat((torch.zeros_like(frame_valid[:1]), pair_valid), 0)
        next_valid = torch.cat((pair_valid, torch.zeros_like(frame_valid[:1])), 0)
        temporal = self.current(values)
        temporal = temporal + self.previous(prev) * prev_valid[:, None, None]
        temporal = temporal + self.following(following) * next_valid[:, None, None]
        output = self.norm(values + F.silu(temporal))
        return torch.where(frame_valid[:, None, None], output, torch.zeros_like(output))


class MotionEncoder(nn.Module):
    def __init__(self, num_vertices: int = 595, width: int = 256, feature_dim: int = 0,
                 temporal_layers: int = 2, vertex_to_part: Tensor | None = None):
        super().__init__()
        if num_vertices <= 0 or width <= 0 or feature_dim < 0 or temporal_layers < 0:
            raise ValueError("Invalid encoder dimensions")
        self.num_vertices, self.width, self.feature_dim = num_vertices, width, feature_dim
        self.input_layer = nn.Linear(16, width)
        self.vertex_embedding = nn.Parameter(torch.empty(num_vertices, width))
        nn.init.normal_(self.vertex_embedding, std=0.02)
        self.feature_layer = nn.Linear(feature_dim, width, bias=False) if feature_dim else None
        self.body_layer = nn.Linear(width, width, bias=False)
        self.input_norm = nn.LayerNorm(width)
        self.temporal = nn.ModuleList(TemporalContextLayer(width) for _ in range(temporal_layers))
        if vertex_to_part is not None:
            mapping = torch.as_tensor(vertex_to_part, dtype=torch.long)
            if mapping.shape != (num_vertices,) or bool((mapping < 0).any()):
                raise ValueError("vertex_to_part must be a nonnegative [N] index mapping")
            unique = torch.unique(mapping)
            if not torch.equal(unique, torch.arange(int(unique[-1]) + 1, device=unique.device)):
                raise ValueError("Body part indices must be contiguous from zero")
            membership = F.one_hot(mapping).to(torch.float32)
            self.register_buffer("part_membership", membership)
            self.register_buffer("part_counts", membership.sum(0).clamp_min(1))
        else:
            self.register_buffer("part_membership", None)
            self.register_buffer("part_counts", None)

    def forward(self, task: MaskedTask) -> Tensor:
        task.validate()
        proposal, context = task.proposal, task.context
        p = proposal.centered_mesh
        t, n = p.shape[:2]
        if n != self.num_vertices:
            raise ValueError("Task topology does not match configured num_vertices")
        dtype, device = p.dtype, p.device
        # Fixed observations and cameras have no learned confidence or geometry.
        allowed = context.allowed.detach() & context.frame_valid.detach()[:, None]
        uv = context.uv.detach().to(dtype)
        evidence = allowed & (context.confidence.detach() > 0) & torch.isfinite(uv).all(-1)
        uv = torch.where(evidence[..., None], uv, torch.zeros_like(uv))
        size = context.image_size.detach().to(dtype)
        uv_norm = uv / size[:, None, :]
        homogeneous = torch.cat((uv, torch.ones_like(uv[..., :1])), -1)
        rays = torch.einsum("tij,tnj->tni", torch.linalg.inv(context.K.detach().to(dtype)), homogeneous)
        # Proposal geometry is in the declared world reference, so camera rays
        # must be rotated into that same reference (directions have no translation).
        rotation = context.T_camera_from_world.detach().to(dtype)[:, :3, :3]
        rays = torch.einsum("tji,tnj->tni", rotation, rays)
        rays = F.normalize(rays, dim=-1, eps=1e-8)
        rays = torch.where(evidence[..., None], rays, torch.zeros_like(rays))
        uv_norm = torch.where(evidence[..., None], uv_norm, torch.zeros_like(uv_norm))
        confidence = torch.where(evidence, context.confidence.detach().to(dtype), torch.zeros_like(context.confidence, dtype=dtype))
        frame_valid = context.frame_valid.detach()
        times = context.timestamps.detach()
        safe_times = torch.where(frame_valid & torch.isfinite(times), times, torch.zeros_like(times))
        first = torch.nonzero(frame_valid, as_tuple=False)
        origin = safe_times[first[0, 0]] if first.numel() else safe_times.new_zeros(())
        relative_time = torch.where(frame_valid, safe_times - origin, torch.zeros_like(safe_times))
        dt = torch.cat((torch.zeros_like(safe_times[:1]), safe_times[1:] - safe_times[:-1]))
        pair_valid = frame_valid[:-1] & frame_valid[1:] & (context.frame_ids[1:] == context.frame_ids[:-1] + 1)
        pair_valid = pair_valid & torch.isfinite(times[1:] - times[:-1]) & ((times[1:] - times[:-1]) > 0)
        valid_dt = torch.cat((torch.zeros_like(frame_valid[:1]), pair_valid))
        dt = torch.where(valid_dt, dt, torch.zeros_like(dt))
        timing = torch.stack((relative_time, dt), -1).to(dtype)[:, None, :].expand(t, n, 2)
        features = torch.cat((p, proposal.root_step[:, None, :].expand(t, n, 3), rays, uv_norm,
                              confidence[..., None], evidence.to(dtype)[..., None], timing,
                              frame_valid.to(dtype)[:, None, None].expand(t, n, 1)), -1)
        h = self.input_layer(features) + self.vertex_embedding[None, :, :]
        if self.feature_layer is not None:
            if context.features is None or context.features.shape != (t, self.feature_dim):
                raise ValueError("Configured image feature_dim needs matching sanitized [T,F] features")
            h = h + self.feature_layer(context.features.detach().to(dtype))[:, None, :]
        # feature_dim=0 explicitly excludes image features from the adapter.
        # A frozen proposal provider may still consume sanitized features.
        if self.part_membership is not None:
            membership = self.part_membership.to(dtype)
            pooled = torch.einsum("np,tnh->tph", membership, h) / self.part_counts.to(dtype)[None, :, None]
            body_context = torch.einsum("np,tph->tnh", membership, pooled)
        else:
            body_context = h.mean(1, keepdim=True).expand_as(h)
        h = self.input_norm(h + self.body_layer(body_context))
        h = torch.where(frame_valid[:, None, None], h, torch.zeros_like(h))
        for layer in self.temporal:
            h = layer(h, pair_valid, frame_valid)
        return h
