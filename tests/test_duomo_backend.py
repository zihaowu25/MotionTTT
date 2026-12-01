"""DuoMo support geometry and native-guidance derivative checks."""

from types import SimpleNamespace

import pytest
import torch

from motionttt.backbones.duomo.cases import read_case
from motionttt.backbones.duomo.geometry import recovery_residual
from motionttt.backbones.duomo.guidance import FiniteCurvatureAccelerationNorm
from motionttt.ttt.episodic import AdaptationFailure


def test_similarity_recovery_uses_disjoint_anchors_and_legal_depth():
    uv = torch.tensor(
        [[[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [2.0, 1.0], [2.0, 2.0], [2.0, 3.0], [3.0, 3.0]]]
    )
    world = torch.cat((uv, torch.ones_like(uv[..., :1])), dim=2)
    targets = SimpleNamespace(
        uv=uv * 2 + 4,
        confidence=torch.ones_like(uv[..., 0]),
        frame_valid=torch.tensor([True]),
        K=torch.eye(3)[None],
        T_camera_from_world=torch.eye(4)[None],
        image_size=torch.tensor([[20.0, 20.0]]),
    )
    anchors = torch.tensor([[True, True, True, True, True, True, False]])
    prediction = SimpleNamespace(mesh_world=world.requires_grad_())
    loss, diagnostics = recovery_residual(prediction, targets, anchors, ~anchors)
    assert loss.item() == pytest.approx(0, abs=1e-7)
    assert diagnostics["scale_min"] == pytest.approx(2.0)
    assert torch.isfinite(torch.autograd.grad(loss, world)[0]).all()
    with pytest.raises(AdaptationFailure, match="reused as anchors"):
        recovery_residual(prediction, targets, anchors, anchors)
    with torch.no_grad():
        world[0, -1, 2] = -1
    with pytest.raises(AdaptationFailure, match="illegal projection"):
        recovery_residual(prediction, targets, anchors, ~anchors)


def test_native_guidance_zero_norm_and_higher_order_gradients_are_finite():
    vector = torch.tensor([[[0.0, 0.0, 0.0], [1e-8, 0.0, 0.0], [3.0, 4.0, 0.0]]], requires_grad=True)
    norm = FiniteCurvatureAccelerationNorm.apply(vector)
    (first,) = torch.autograd.grad(norm.sum(), vector, create_graph=True)
    torch.testing.assert_close(norm, torch.linalg.vector_norm(vector, dim=2))
    torch.testing.assert_close(
        first[0], torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.6, 0.8, 0.0]])
    )
    (second,) = torch.autograd.grad(first.sum(), vector)
    assert torch.isfinite(second).all()
    torch.testing.assert_close(second[0, 0], torch.zeros(3))


def test_case_reader_rejects_supervised_inputs(tmp_path):
    torch.save({"format": "motionttt.duomo.case.v1", "contains_labels": True}, tmp_path / "case.pt")
    with pytest.raises(ValueError, match="label-free"):
        read_case(tmp_path, "cpu", 2)
