"""DuoMo camera-to-world diffusion, per-video adaptation, and basis training."""

from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

from motionttt.ttt.episodic import AdaptationFailure, adapt_episode
from motionttt.ttt.fast_weights import LowRankFastWeights
from .cases import read_case
from .geometry import recovery_residual
from .sampling import sample_support


class Prediction(NamedTuple):
    centered_mesh: torch.Tensor
    mesh_world: torch.Tensor
    root_world: torch.Tensor


class Backend:
    dimension = 512

    def __init__(self, config: dict, device: str):
        paths = config["paths"]
        upstream = Path(paths["upstream_root"]).resolve()
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("DuoMo requires CUDA")
        if self.device.index is not None:
            torch.cuda.set_device(self.device)
        if not (upstream / "src/models/duomo_diffusion.py").is_file():
            raise FileNotFoundError(f"DuoMo source missing under {upstream}")
        existing = sys.modules.get("src")
        if existing and str(upstream / "src") not in list(getattr(existing, "__path__", [])):
            raise RuntimeError("Use a separate Python process for each upstream backbone")
        sys.path.insert(0, str(upstream))
        module = importlib.import_module("src.models.duomo_diffusion")

        class Diffusion(module.Mesh_Motion_Diffusion):
            def create_utilities(self, device):
                # Sparse generation needs no converter. Load SMPL-X only for export.
                pass

        checkpoints = Path(paths.get("checkpoint_root", upstream / "data/checkpoints"))
        self.model = Diffusion(
            str(checkpoints / "duomo_cam"), str(checkpoints / "duomo_world"), device=str(self.device)
        )
        for network in (self.model.cs_model, self.model.ws_model):
            network.eval().requires_grad_(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.process = self.model.ws_model
        layer = self.process.model.model.transformer_blocks[-1]
        self.fast = LowRankFastWeights(
            layer,
            self.dimension,
            int(config.get("rank", 96)),
            int(config.get("basis_seed", 20261005)),
            device=self.device,
        )
        self.basis = self.fast.basis
        self.inner_lr = float(config.get("inner_lr", 0.006968142606265848))
        self.sampling_steps = int(config.get("sampling_steps", 50))
        self.world_guidance = (1.0, 200.0, 0.0)
        self.chunk_size = int(config.get("support_batch_size", 2))
        if self.sampling_steps <= 0 or self.chunk_size <= 0 or self.inner_lr <= 0:
            raise ValueError("Sampling steps, support batch size, and learning rate must be positive")
        self.converter = None
        self.smplx_dir = Path(paths.get("smplx_model_dir", upstream / "data/body_models/smplx"))
        self.converter_path = Path(
            paths.get("converter_checkpoint", checkpoints / "converter/converter.pth.tar")
        )

    def initial_basis(self):
        return self.fast.basis.detach().clone()

    def initial_weight(self):
        return self.fast.initial_weight()

    def active(self, weight):
        return self.fast.active(weight, self.basis)

    @contextmanager
    def _using_basis(self, basis):
        if basis is None or basis.shape != self.fast.basis.shape or not torch.isfinite(basis).all():
            raise ValueError("Invalid DuoMo update basis")
        previous = self.basis
        self.basis = basis.to(device=self.device, dtype=torch.float32)
        try:
            yield
        finally:
            self.basis = previous

    @staticmethod
    def clone_batch(batch):
        return {k: v.clone() for k, v in batch.items()}

    def sample(self, batch, weight):
        length = batch["lo6d_mesh_lift"].shape[1]
        with self.active(weight):
            with torch.no_grad():
                conditions = self.process.model.prepare_cond(self.clone_batch(batch), length)
            guidance = self.model.ws_guidance(batch, scale=list(self.world_guidance))
            return self.process.ddim(
                shape=(1, length, 1788),
                steps=self.sampling_steps,
                cfg_weight=0,
                zero_noise=True,
                guidance_fn=guidance,
                guidance_type="x0",
                **conditions,
            )

    def decode_world(self, sample, batch):
        decoded = {
            "lo6d_mesh_1": sample[..., :-3],
            "lo6d_vel_1": sample[..., -3:],
            "lo6d_root_1": batch["lo6d_root_lift"],
            "valid_frame": batch["valid_frame"],
        }
        for processor in reversed(self.process.prep.preprocessors):
            decoded = processor._unapply_preprocessor(decoded)
        from src.utils.eval_utils import mesh_fft

        return mesh_fft(decoded["lo6d_mesh_1"], 0.2)[0]

    def _fixed_root(self, cache, sample):
        world = self.decode_world(sample, cache["batch"])
        roots = torch.einsum("n,tnc->tc", cache["root_weights"], world)
        frozen = torch.einsum("n,tnc->tc", cache["root_weights"], cache["baseline_mesh"])
        centered = world - roots[:, None]
        return Prediction(centered, centered + frozen[:, None], frozen)

    def support_loss(self, episode, weight, mode):
        losses, details = [], []
        for start in range(0, len(episode["supports"]), self.chunk_size):
            supports = episode["supports"][start : start + self.chunk_size]
            samples = sample_support(self, [v["cache"] for v in supports], weight)
            for support, sample in zip(supports, samples):
                pred = self._fixed_root(support["cache"], sample)
                loss, stats = recovery_residual(
                    pred, episode["targets"], support["anchors"], support["target_mask"], mode
                )
                losses.append(loss)
                details.append(stats)
        return torch.stack(losses).mean(), details

    def _adapt(self, episode, steps, meta):
        cfg = {"inner_steps": steps, "inner_lr": self.inner_lr, "loss_mode": "similarity"}
        return adapt_episode(self, episode, cfg, meta=meta)

    def _generate(self, cache, weight):
        sample = self.sample(cache["batch"], weight)
        return self._fixed_root(cache, sample)

    def prepare_branch(self, batch, root_weights, seed):
        """Lift observed camera motion and cache the native world's frozen root."""
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with torch.no_grad():
                lifted = self.process.prep(self.model.recon_cs_motion(batch, self.sampling_steps, 100.0))
            world = self.decode_world(self.sample(lifted, None), lifted)
        return {
            "batch": {k: v.detach().cpu() for k, v in lifted.items()},
            "baseline_mesh": world.detach().cpu(),
            "root_weights": root_weights.detach().cpu(),
        }

    @torch.no_grad()
    def _vertices(self, world):
        if self.converter is None:
            if not (self.smplx_dir / "SMPLX_NEUTRAL.npz").is_file():
                raise FileNotFoundError(f"Expected licensed SMPLX_NEUTRAL.npz in {self.smplx_dir}")
            module = importlib.import_module("src.models.converter.lod6_to_smplx")
            module.SMPLX_MODEL_DIR = str(self.smplx_dir)
            self.converter = module.LOD2SMPLX().to(self.device)
            state = torch.load(self.converter_path, map_location="cpu", weights_only=True)
            self.converter.load_state_dict(state["model"])
            self.converter.eval().requires_grad_(False)
        glob, pose, betas, trans, left, right = self.converter(
            world, inference=True, post_optimization=False
        )
        return self.converter.smplx(
            global_orient=glob[:, None],
            body_pose=pose,
            betas=betas,
            transl=trans,
            left_hand_pose=left,
            right_hand_pose=right,
        ).vertices

    def infer(self, case, mode, basis, supports, steps):
        if mode not in {"frozen", "fixed", "meta"} or steps < 0 or supports < 0:
            raise ValueError("Invalid inference configuration")
        episode = read_case(case, self.device, supports if mode != "frozen" and steps else 0)
        active_basis = basis if mode == "meta" else self.initial_basis()
        status = {
            "status": "ready",
            "applied_steps": 0,
            "requested_steps": steps,
            "fallback_reason": None,
            "trace": [],
            "labels_read": False,
        }
        with torch.enable_grad(), self._using_basis(active_basis):
            weight = self.initial_weight()
            if mode != "frozen" and steps:
                try:
                    weight, trace = self._adapt(episode, steps, meta=False)
                    prediction = self._generate(episode["final"], weight)
                    if not torch.isfinite(prediction.mesh_world).all():
                        raise AdaptationFailure("Nonfinite adapted mesh")
                    status.update(applied_steps=steps, trace=trace)
                except AdaptationFailure as exc:
                    status.update(status="fallback", fallback_reason=str(exc))
                    prediction = self._generate(episode["final"], self.initial_weight())
            else:
                prediction = self._generate(episode["final"], weight)
        vertices = self._vertices(prediction.mesh_world.detach())
        if not torch.isfinite(vertices).all():
            raise FloatingPointError("DuoMo generated invalid SMPL-X vertices")
        arrays = {
            "frame_ids": episode["targets"].frame_ids,
            "root_world": prediction.root_world,
            "mesh_595_world": prediction.mesh_world,
            "vertices_world": vertices,
        }
        return {k: v.detach().cpu().numpy() for k, v in arrays.items()}, status

    @torch.enable_grad()
    def train_step(self, case, labels, basis, supports, steps):
        if supports < 1 or steps < 1:
            raise ValueError("Basis training requires supports and inner updates")
        episode = read_case(case, self.device, supports)
        with np.load(labels, allow_pickle=False) as target:
            if not np.array_equal(target["frame_ids"], episode["targets"].frame_ids.cpu().numpy()):
                raise ValueError("Training labels use a different frame sequence")
            gt = torch.as_tensor(target["centered_mesh"], device=self.device, dtype=torch.float32)
            hidden = torch.as_tensor(target["hidden_valid"], device=self.device)
        if (
            hidden.dtype != torch.bool
            or hidden.shape != episode["targets"].uv.shape[:-1]
            or gt.shape != (*hidden.shape, 3)
        ):
            raise ValueError("Expected centered_mesh [T,595,3] and boolean hidden_valid [T,595]")
        if not hidden.any() or not torch.isfinite(gt[hidden]).all():
            raise ValueError("Empty or nonfinite training target")
        active_basis = basis.detach().to(self.device).requires_grad_(True)
        with self._using_basis(active_basis):
            weight, _ = self._adapt(episode, steps, meta=True)
            sample = sample_support(self, [episode["final"]], weight)[0]
            prediction = self._fixed_root(episode["final"], sample)
            residual = prediction.centered_mesh[hidden] - gt[hidden]
            loss = (torch.sqrt(residual.square().sum(-1) + 1e-6) - 0.001).mean()
            gradient = torch.autograd.grad(loss, active_basis)[0]
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite basis gradient")
        return loss.detach(), gradient.detach()

    def close(self):
        self.fast.close()
