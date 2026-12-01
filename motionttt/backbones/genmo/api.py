"""GENMO inference and shared-basis training on prepared video episodes."""

from pathlib import Path

import torch

from motionttt.ttt.episodic import AdaptationFailure, adapt_episode
from .adapter import GEMAdapter
from .inputs import load_case


class Backend:
    def __init__(self, config: dict, device: str):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("GENMO's native model requires a CUDA device")
        if self.device.index is not None:
            torch.cuda.set_device(self.device)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.paths = config["paths"]
        self.settings = {
            "sampling_steps": 50,
            "cfg_scale": 2.5,
            "rank": 96,
            "basis_seed": 20261005,
            "visible_weight": 1.0,
            "checkpoint_sampling": True,
            "inner_lr": 0.03,
        }
        self.settings.update({k: config[k] for k in self.settings if k in config})
        self.settings.update(
            {
                k: str(Path(self.paths[k]).expanduser().resolve())
                for k in ("upstream_root", "checkpoint")
            }
        )
        self.adapter = GEMAdapter(self.settings)
        self.fixed = self.adapter.basis.detach().clone()
        self.geometry = None

    def initial_basis(self):
        return self.fixed.detach().clone()

    def _basis(self, value):
        if not isinstance(value, torch.Tensor) or value.shape != self.fixed.shape:
            raise ValueError(f"Expected basis with shape {tuple(self.fixed.shape)}")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError("Basis must contain finite floating-point values")
        return value.detach().to(self.fixed)

    def infer(self, case, mode, basis, supports, steps):
        if mode not in {"frozen", "fixed", "meta"} or steps < 0 or supports < 0:
            raise ValueError("Invalid GENMO inference mode or update budget")
        self.adapter.basis = self._basis(basis) if mode == "meta" else self.fixed
        episode = load_case(case, 0 if mode == "frozen" else supports)
        weight, trace, fallback = None, [], None
        if mode != "frozen" and steps:
            try:
                weight, trace = adapt_episode(
                    self.adapter,
                    episode,
                    {
                        "inner_steps": steps,
                        "inner_lr": self.settings["inner_lr"],
                        "loss_mode": "similarity",
                        "inner_clip": None,
                    },
                )
            except AdaptationFailure as exc:
                fallback = str(exc)
        with torch.no_grad():
            prediction = self.adapter.reconstruct(episode["final"], weight, full=True)
            if not torch.isfinite(prediction["vertices_world"]).all() and weight is not None:
                fallback = "Adapted deployment vertices are nonfinite"
                prediction = self.adapter.reconstruct(episode["final"], None, full=True)
            if not all(
                torch.isfinite(prediction[k]).all() for k in ("vertices_world", "root_world")
            ):
                raise ValueError("No finite GENMO reconstruction for this input")
        arrays = {
            k: prediction[k].detach().cpu().numpy()
            for k in ("root_world", "vertices_world", "joints_world")
        }
        arrays["frame_ids"] = episode["frame_ids"].numpy()
        status = {
            "status": "fallback" if fallback else "ready",
            "fallback_reason": fallback,
            "requested_steps": steps,
            "applied_steps": 0 if fallback else len(trace),
            "trace": trace,
        }
        return arrays, status

    def train_step(self, case, labels, basis, supports, steps):
        # Only this training entry point can open 3D supervision.
        from .training import SurfaceGeometry, read_labels, balanced_error, meta_gradient

        if steps < 1 or supports < 1:
            raise ValueError("Basis training requires at least one support and one inner update")
        episode = load_case(case, supports)
        if not episode["supports"]:
            raise AdaptationFailure(episode.get("fallback_reason") or "No usable training support")
        if self.geometry is None:
            self.geometry = SurfaceGeometry(self.paths, self.fixed.device)
        target = read_labels(Path(labels), episode, self.fixed.device)
        self.adapter.basis = self._basis(basis).clone().requires_grad_(True)

        def outer(weight):
            prediction = self.adapter.reconstruct(
                episode["final"], weight, full=True, differentiable=True
            )
            return balanced_error(prediction["vertices_world"], target, self.geometry)

        try:
            loss, gradient = meta_gradient(
                self.adapter, episode, steps, self.settings["inner_lr"], outer
            )
            return loss, gradient.to(basis)
        finally:
            self.adapter.basis = self.fixed

    def close(self):
        self.adapter.close()
