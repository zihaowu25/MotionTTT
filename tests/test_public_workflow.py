import json

import numpy as np
import pytest
import torch

from motionttt.basis import load_basis, save_basis
from motionttt.metrics import mesh_errors
from motionttt.training import train
from motionttt.ttt.fast_weights import LowRankFastWeights


def test_full_mesh_pve_respects_pelvis_camera_and_domains():
    # The pelvis is at pixel 0, a hidden vertex is at 1.5, and the last vertex is off-screen.
    gt = np.array([[[0, 0, 1], [1.5, 0, 1], [2, 0, 1]]])
    mask = np.array([[[False, True]]])
    truth = dict(
        frame_ids=[4],
        vertices_world=gt,
        pelvis_weights=[1.0, 0, 0],
        valid=[True],
        deployment_mask=mask,
        T_camera_from_world=np.eye(4),
        K=np.eye(3),
    )
    vertices = gt + [2.0, -0.2, 1.0]
    vertices[0, 1, 1] += 0.015
    prediction = dict(frame_ids=[4], vertices_world=vertices)
    metrics = mesh_errors(prediction, truth)
    assert metrics["hidden"]["vertices"] == 1
    assert metrics["hidden"]["pve_mm"] == pytest.approx(15)
    assert metrics["clear"]["pve_mm"] == pytest.approx(0)
    assert metrics["all"]["pve_mm"] == pytest.approx(5)
    truth["deployment_mask"] = np.zeros_like(mask)
    assert mesh_errors(prediction, truth)["hidden"] == {"vertices": 0, "pve_mm": None}
    vertices[0, 2] = np.nan
    with pytest.raises(ValueError, match="Invalid prediction"):
        mesh_errors(prediction, truth)


def test_fast_weights_are_scoped_to_video():
    layer = torch.nn.Identity()
    adapter = LowRankFastWeights(layer, 8, rank=3, device="cpu")
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    with adapter.active(adapter.initial_weight()):
        assert torch.equal(layer(x), x)
    with adapter.active(torch.ones(8, 3)):
        assert not torch.equal(layer(x), x)
    assert torch.equal(layer(x), x)
    adapter.close()


def test_native_basis_is_backbone_specific(tmp_path):
    path = tmp_path / "basis.npz"
    value = torch.ones(512, 96)
    save_basis(path, value, "duomo", {"training_seed": 11})
    assert torch.equal(load_basis(path, "duomo"), value)
    with pytest.raises(ValueError, match="backbone mismatch"):
        load_basis(path, "genmo")
    with pytest.raises(FileExistsError):
        save_basis(path, value, "duomo", {})


def test_interrupted_training_resume_matches_uninterrupted(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(backbone="duomo", paths={})))
    case = tmp_path / "case"
    case.mkdir()
    (case / "case.pt").write_bytes(b"prepared")
    label = tmp_path / "labels.npz"
    label.write_bytes(b"labels")
    manifest = tmp_path / "train.json"
    manifest.write_text(
        json.dumps([dict(split="train", case="case", labels=label.name)] * 2)
    )
    events = {"calls": 0, "interrupt": True}

    class ToyBackend:
        def initial_basis(self):
            return torch.ones(512, 96)

        def train_step(self, case, labels, basis, supports, steps):
            events["calls"] += 1
            if events["interrupt"] and events["calls"] == 2:
                raise InterruptedError
            gradient = torch.randn_like(basis)
            return (basis * gradient).mean().detach(), gradient

        def close(self):
            pass

    monkeypatch.setattr("motionttt.training.backend_for", lambda *_: ToyBackend())
    kwargs = dict(config_path=config, manifest=manifest, updates=2, device="cpu")
    resumed = tmp_path / "resumed"
    with pytest.raises(InterruptedError):
        train(output=resumed, **kwargs)
    events["interrupt"] = False
    train(output=resumed, resume=True, **kwargs)
    train(output=tmp_path / "direct", **kwargs)
    assert torch.equal(
        load_basis(resumed / "basis.npz", "duomo"),
        load_basis(tmp_path / "direct/basis.npz", "duomo"),
    )
    label.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        train(output=resumed, resume=True, **kwargs)
