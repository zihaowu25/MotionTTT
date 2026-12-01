"""Differentiable integration of the pinned external GEM research model.

The denoiser, DDIM single-step operation, CFG and body decoder remain upstream.
Only the loop orchestration and project-owned low-rank update are added here.
"""

from contextlib import redirect_stdout
from contextlib import contextmanager
from pathlib import Path
import io
import os
import sys
import torch
from torch.utils.checkpoint import checkpoint
from .inputs import tensor_tree
from motionttt.ttt.fast_weights import LowRankFastWeights
from motionttt.ttt.objectives import aligned_recovery
from motionttt.ttt.episodic import AdaptationFailure


class _Captured(Exception):
    pass


@contextmanager
def upstream_workdir(root):
    """Upstream's licensed body model assets are resolved against its checkout."""
    previous = Path.cwd()
    try:
        os.chdir(root)
        yield
    finally:
        os.chdir(previous)


class GEMAdapter:
    def __init__(self, cfg):
        torch.set_num_threads(4)
        self.cfg = cfg
        self.root = Path(cfg["upstream_root"]).resolve()
        sys.path.insert(0, str(self.root))
        sys.path.insert(0, str(self.root / "scripts/demo"))
        from demo_utils import load_model

        with upstream_workdir(self.root):
            self.model = load_model(cfg["checkpoint"]).float().eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.network = self.model.pipeline.denoiser3d
        if self.network.regression_only or self.network.mask_localpose:
            raise ValueError("Full non-self-conditioned diffusion is required")
        self.steps = int(cfg["sampling_steps"])
        if self.steps != 50:
            self.network.model_cfg.diffusion.test_timestep_respacing = str(self.steps)
            self.network.model_cfg.diffusion.gen_only_test_timestep_respacing = str(self.steps)
            self.network.init_diffusion()
        self.network.model_cfg.diffusion.guidance_param = cfg["cfg_scale"]
        self.process = self.network.test_gen_only_diffusion
        if self.process.num_timesteps != self.steps:
            raise ValueError("Actual diffusion timestep count differs from configuration")
        dimension = self.network.denoiser.latent_dim
        self.fast = LowRankFastWeights(
            self.network.denoiser.blocks[-1], dimension, cfg["rank"], cfg["basis_seed"]
        )
        self.dimension = dimension
        self.lite = self.model.pipeline.endecoder.smplx_model
        from gem.utils.smplx_utils import make_smplx

        with upstream_workdir(self.root):
            self.full_body = make_smplx("supermotion").cuda().float().eval()
        for parameter in self.full_body.parameters():
            parameter.requires_grad_(False)
        self.checkpoint_sampling = cfg.get("checkpoint_sampling", True)

    @property
    def basis(self):
        return self.fast.basis

    @basis.setter
    def basis(self, value):
        self.fast.basis = value

    def initial_weight(self):
        return self.fast.initial_weight()

    def capture_inputs(self, data):
        captured = {}
        original = self.model.pipeline.forward

        def capture(batch, **kwargs):
            captured["batch"] = tensor_tree(batch, "cpu")
            raise _Captured()

        self.model.pipeline.forward = capture
        try:
            with torch.no_grad(), redirect_stdout(io.StringIO()):
                self.model.predict(data, static_cam=False, postproc=False)
        except _Captured:
            pass
        finally:
            self.model.pipeline.forward = original
        if not captured:
            raise RuntimeError("Native GEM input assembly was not captured")
        batch = captured["batch"]
        if batch["target_x"].count_nonzero() or batch["motion"].count_nonzero():
            raise ValueError("Prediction-side placeholder contains nonzero motion labels")
        if any(k.startswith("gt_") or k.startswith("smpl_params_") for k in batch):
            raise ValueError("Body labels found in a prediction input")
        return batch

    def prepare_role(self, data, calibration, seed):
        batch = self.capture_inputs(data)
        role = dict(batch=batch, **calibration, seed=int(seed), contains_labels=False)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(int(seed))
            role["noise"] = torch.randn_like(batch["motion"].cuda()).cpu()
        with torch.no_grad():
            raw = self.sample(role, None)
            decoded = self.model.pipeline.endecoder.decode(raw["pred_x"])
            from gem.utils.cam_utils import compute_transl_full_cam

            trans = compute_transl_full_cam(
                raw["pred_cam"], batch["bbx_xys"].cuda(), batch["K_fullimg"].cuda()
            )[0]
            rest = self.lite.get_skeleton(decoded["betas"])[0, :, 0]
            role["root_camera"] = (rest + trans).cpu()
        return tensor_tree(role)

    def sample(self, role, weight, differentiable=False):
        if role.get("contains_labels") is not False:
            raise ValueError("Role must be label-free")
        from gem.network.gem_cfg_sampler import ClassifierFreeSampleModel

        batch = tensor_tree(role["batch"], "cuda")
        denoiser = self.network.denoiser
        cfg_enabled = self.network.args.get("use_cfg_sampler_for_gen", False)
        denoiser = (
            ClassifierFreeSampleModel(denoiser, mask_localpose=False) if cfg_enabled else denoiser
        )

        # Every step gets fresh kwargs: upstream DDIM writes pred_x_start into y.
        # That field is unused when mask_localpose=False and must not be deep-copied
        # as a nonleaf tensor by the native CFG wrapper on the following step.
        def single(state, w, basis, index):
            y = {
                "text": batch.get("caption", [""]),
                "f_cond": batch["f_cond"],
                "f_uncond": batch["f_uncond"],
                "f_empty": batch["f_empty"],
                "mask": torch.arange(batch["L"], device="cuda")[None] < batch["length"][:, None],
                "length": batch["length"],
            }
            if "encoded_text" in batch:
                y["encoded_text"] = batch["encoded_text"]
            if cfg_enabled:
                y["scale"] = self.cfg["cfg_scale"]
            kwargs = dict(y=y, inputs=batch, sample_indices_dict=batch["sample_indices_dict"])
            timestep = torch.full((state.shape[0],), index, dtype=torch.long, device=state.device)
            with self.fast.active(w, basis):
                result = self.process.ddim_sample(
                    denoiser, state, timestep, clip_denoised=False, model_kwargs=kwargs, eta=0.0
                )
            return result

        state = role["noise"].cuda()
        out = None
        for index in reversed(range(self.steps)):
            if differentiable and self.checkpoint_sampling:
                # Explicit w/A inputs and scoped activation also apply during
                # checkpoint recomputation, including the second-order meta pass.
                out = checkpoint(
                    lambda x, w, a, i=index: single(x, w, a, i),
                    state,
                    weight,
                    self.basis,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                out = single(state, weight, self.basis, index)
            state = out["sample"]
        if out is None:
            raise RuntimeError("Empty sampling chain")
        out["pred_x"] = out["pred_xstart"]
        return out

    def reconstruct(self, role, weight, full=False, differentiable=False):
        raw = self.sample(role, weight, differentiable=differentiable)
        decoded = self.model.pipeline.endecoder.decode(raw["pred_x"])
        betas, pose, orient = [decoded[k][0] for k in ("betas", "body_pose", "global_orient")]
        root_camera = role["root_camera"].cuda()
        rest = self.lite.get_skeleton(decoded["betas"])[0, :, 0]
        trans = root_camera - rest
        parameters = dict(betas=betas, body_pose=pose, global_orient=orient, transl=trans)
        _, joints = self.lite(**parameters)
        K = role["K"].cuda()
        homogeneous = torch.einsum("tij,tnj->tni", K, joints)
        uv = homogeneous[..., :2] / homogeneous[..., 2:]
        T = role["T_camera_from_world"].cuda()

        def world(points):
            return torch.einsum("tnc,tcd->tnd", points - T[:, None, :3, 3], T[:, :3, :3])

        root_world = world(root_camera[:, None])[:, 0]
        result = dict(
            uv=uv, depth=joints[..., 2], root_world=root_world, joints_world=world(joints)
        )
        if full:
            vertices = self.full_body(**parameters).vertices
            result["vertices_world"] = world(vertices)
        return result

    def support_loss(self, episode, weight, mode):
        losses, details = [], []
        for support in episode["supports"]:
            prediction = self.reconstruct(support["role"], weight, differentiable=True)
            anchors = support["anchors"].cuda()
            target_mask = support["target_mask"].cuda()
            if (prediction["depth"][anchors | target_mask] <= 0.01).any():
                raise AdaptationFailure("Required joint has nonpositive depth")
            loss, diag = aligned_recovery(
                prediction["uv"],
                episode["target_uv"].cuda(),
                episode["target_confidence"].cuda(),
                anchors,
                target_mask,
                episode["image_size"].cuda(),
                mode,
            )
            if self.cfg.get("visible_weight", 1.0):
                visible, _ = aligned_recovery(
                    prediction["uv"],
                    episode["target_uv"].cuda(),
                    episode["target_confidence"].cuda(),
                    torch.zeros_like(anchors),
                    anchors,
                    episode["image_size"].cuda(),
                    "full2d",
                )
                diag.update(recovery=float(loss.detach()), visible=float(visible.detach()))
                loss = loss + self.cfg.get("visible_weight", 1.0) * visible
            losses.append(loss)
            details.append(diag)
        return torch.stack(losses).mean(), details

    def close(self):
        self.fast.close()
