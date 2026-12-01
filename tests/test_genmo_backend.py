"""Regression checks for GENMO's second-order update and training labels."""

import numpy as np
import pytest
import torch

from motionttt.backbones.genmo.training import balanced_error, meta_gradient, read_labels


class ScalarAdapter:
    def __init__(self):
        self.basis = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)

    def initial_weight(self):
        return torch.zeros_like(self.basis, requires_grad=True)

    def support_loss(self, episode, weight, mode):
        objectives = [(weight * self.basis - target).square() for target in episode["supports"]]
        return torch.stack(objectives).mean(), []


def test_recomputed_gradient_matches_unrolled_sgd():
    model = ScalarAdapter()
    episode = {"supports": [2.0, -0.5]}
    rate = 0.3

    def outer(weight):
        return (weight * model.basis - 1.5).square()

    objective, recomputed = meta_gradient(model, episode, 3, rate, outer)
    weight = model.initial_weight()
    for _ in range(3):
        loss, _ = model.support_loss(episode, weight, "similarity")
        (grad,) = torch.autograd.grad(loss, weight, create_graph=True)
        weight = weight - rate * grad
    expected = outer(weight)
    (derivative,) = torch.autograd.grad(expected, model.basis)
    torch.testing.assert_close(objective, expected.detach())
    torch.testing.assert_close(recomputed, derivative)


def test_packed_mask_training_domains_and_balanced_weights(tmp_path):
    frame_ids = np.array([7])
    camera = torch.eye(3)[None]
    episode = {
        "frame_ids": torch.tensor(frame_ids),
        "image_size": torch.tensor([[4, 4]]),
        "final": {"K": camera, "T_camera_from_world": torch.eye(4)[None]},
    }
    points = np.zeros((1, 595, 3), np.float32)
    points[..., 2] = 1.0
    points[0, 0, :2] = [1.9, 1.1]
    points[0, 1, :2] = [1.9, 2.0]
    points[0, 2, 0] = 9.0
    points[0, 3, :] = [-1.9, -1.1, -1.0]
    points[0, 4, :] = np.nan
    valid = np.zeros((1, 595), bool)
    valid[0, :4] = True
    mask = np.zeros((1, 4, 4), bool)
    mask[0, 1, 1] = True
    np.savez(tmp_path / "mask.npz", shape=mask.shape, packed=np.packbits(mask))
    np.savez(
        tmp_path / "labels.npz",
        mesh_world=points,
        label_valid=valid,
        frame_ids=frame_ids,
        root_world=np.zeros((1, 3), np.float32),
    )
    manifest = tmp_path / "labels.json"
    manifest.write_text('{"split":"train","labels":"labels.npz","deployment_mask":"mask.npz"}')
    target, hidden, clear = read_labels(manifest, episode, "cpu")
    assert hidden.nonzero().tolist() == [[0, 0]]
    assert clear.nonzero().tolist() == [[0, 1], [0, 2], [0, 3]]
    prediction = torch.nan_to_num(target).clone()
    prediction[hidden] += torch.tensor([2.0, 0.0, 0.0])
    prediction.requires_grad_()

    class IdentityGeometry:
        def centered(self, vertices):
            return vertices

    loss = balanced_error(prediction, (target, hidden, clear), IdentityGeometry())
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    assert prediction.grad.isfinite().all()
    manifest.write_text('{"split":"test","labels":"labels.npz","deployment_mask":"mask.npz"}')
    with pytest.raises(ValueError, match="training labels"):
        read_labels(manifest, episode, "cpu")
