"""Three-dimensional outer supervision and reverse differentiation of inner SGD."""

import json

import numpy as np
import torch

from motionttt.ttt.episodic import AdaptationFailure
from .raster import load_mask


class SurfaceGeometry:
    def __init__(self, paths, device):
        import joblib

        # Import mapping assets only from a trusted provider.
        self.mapping = joblib.load(paths["surface_mapping"]).float().to(device)
        if self.mapping.layout != torch.strided:
            self.mapping = self.mapping.to_sparse_coo().coalesce()
        joints = torch.load(
            paths["pelvis_regressor"], map_location=device, weights_only=True
        ).to_dense()
        if self.mapping.shape != (595, 10475) or joints.shape != (21, 595):
            raise ValueError("Expected the 595-point SMPL-X map and 21-joint regressor")
        self.pelvis = joints[12].float()

    def centered(self, vertices):
        flat = vertices.permute(1, 0, 2).reshape(10475, -1)
        sparse = (self.mapping @ flat).reshape(595, len(vertices), 3).permute(1, 0, 2)
        return sparse - torch.einsum("v,tvc->tc", self.pelvis, sparse)[:, None]


def read_labels(path, episode, device):
    raster_path = None
    if path.suffix == ".json":
        manifest = json.loads(path.read_text())
        if "split" in manifest and manifest["split"] != "train":
            raise ValueError("Use only training labels for basis learning")
        raster_path = path.parent / manifest["deployment_mask"]
        path = path.parent / manifest["labels"]
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["frame_ids"], episode["frame_ids"].numpy()):
            raise ValueError("Training labels and deployment frames must match")
        points = torch.as_tensor(data["mesh_world"], device=device, dtype=torch.float32)
        root = torch.as_tensor(data["root_world"], device=device, dtype=torch.float32)
        valid = torch.as_tensor(data["label_valid"], device=device, dtype=torch.bool)
        hidden = (
            torch.as_tensor(data["hidden"], device=device, dtype=torch.bool)
            if "hidden" in data
            else None
        )
    count = len(episode["frame_ids"])
    if points.shape != (count, 595, 3) or valid.shape != (count, 595) or root.shape != (count, 3):
        raise ValueError("Invalid sparse training mesh, root, or validity shape")
    if not torch.isfinite(points[valid]).all() or not torch.isfinite(root).all():
        raise ValueError("Nonfinite valid training labels")
    if hidden is None:
        if raster_path is None:
            raise ValueError("Provide a hidden point mask or a JSON manifest with deployment_mask")
        mask = torch.from_numpy(load_mask(raster_path)).to(device)
        if (
            not torch.equal(
                episode["image_size"], torch.tensor([mask.shape[2], mask.shape[1]]).expand(count, 2)
            )
            or len(mask) != count
        ):
            raise ValueError("Training raster and deployment images are not aligned")
        role = episode["final"]
        transform = role["T_camera_from_world"].to(device)
        camera = (
            torch.einsum("tij,tnj->tni", transform[:, :3, :3], points) + transform[:, None, :3, 3]
        )
        image = torch.einsum("tij,tnj->tni", role["K"].to(device), camera)
        uv = image[..., :2] / image[..., 2:]
        x, y = uv.floor().long().unbind(-1)
        inside = (x >= 0) & (x < mask.shape[2]) & (y >= 0) & (y < mask.shape[1])
        hit = mask[
            torch.arange(count, device=device)[:, None],
            y.clamp(0, mask.shape[1] - 1),
            x.clamp(0, mask.shape[2] - 1),
        ]
        hidden = hit & inside & (camera[..., 2] > 0.01)
    if hidden.shape != valid.shape:
        raise ValueError("Training visibility and validity shapes disagree")
    return points - root[:, None], valid & hidden, valid & ~hidden


def balanced_error(vertices, target, geometry):
    surface, hidden, clear = target
    if not hidden.any() or not clear.any():
        raise AdaptationFailure("Training requires both hidden and clear supervision")
    residual = geometry.centered(vertices) - surface
    # Reduce only valid points before taking a norm, keeping invalid labels out of autograd.
    return 0.5 * (residual[hidden].norm(dim=-1).mean() + residual[clear].norm(dim=-1).mean())


def meta_gradient(adapter, episode, steps, learning_rate, outer):
    """Compute the exact shared-basis gradient for unrolled, unclipped SGD.

    Supports are accumulated separately to limit memory. In reverse order, each
    update contributes a mixed derivative to the basis and a Hessian-vector
    product to the adjoint of the preceding fast weights.
    """
    supports = [dict(episode, supports=[s]) for s in episode["supports"]]
    if not supports:
        raise AdaptationFailure("Training requires at least one support")
    weight = adapter.initial_weight()
    states = []
    for _ in range(steps):
        states.append(weight.detach())
        gradient = torch.zeros_like(weight)
        for support in supports:
            loss, _ = adapter.support_loss(support, weight, "similarity")
            if not torch.isfinite(loss):
                raise AdaptationFailure("Nonfinite support objective")
            gradient.add_(torch.autograd.grad(loss, weight)[0].detach())
        if not torch.isfinite(gradient).all():
            raise AdaptationFailure("Nonfinite support gradient")
        weight = (weight.detach() - learning_rate * gradient / len(supports)).requires_grad_(True)
    loss = outer(weight)
    if not torch.isfinite(loss):
        raise AdaptationFailure("Nonfinite outer objective")
    value = loss.detach()
    adjoint, basis_gradient = torch.autograd.grad(loss, (weight, adapter.basis))
    del loss
    for state in reversed(states):
        weight = state.requires_grad_(True)
        previous = adjoint.clone()
        for support in supports:
            loss, _ = adapter.support_loss(support, weight, "similarity")
            gradient = torch.autograd.grad(loss, weight, create_graph=True)[0]
            dw, da = torch.autograd.grad((gradient * adjoint).sum(), (weight, adapter.basis))
            previous = previous - learning_rate * dw.detach() / len(supports)
            basis_gradient = basis_gradient - learning_rate * da.detach() / len(supports)
        adjoint = previous
    if not torch.isfinite(basis_gradient).all():
        raise AdaptationFailure("Nonfinite outer gradient")
    return value, basis_gradient.detach()
