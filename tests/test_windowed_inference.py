"""CPU acceptance of independent windows, fixed deployment and residual fusion.

Generated fixtures validate mathematical/data-flow properties only; no RGB
frontend, real-video accuracy or learned TTT benefit is established here.
"""
import dataclasses
import tempfile
import unittest
import torch

from motionttt.contracts import ObservationBundle, MotionPrediction
from motionttt.backbones.external_mesh_provider import SyntheticMathProvider
from motionttt.backbones.proposal_cache import ProposalCache
from motionttt.data.episodes import EpisodeConfig
from motionttt.inference.adaptation import AdaptationConfig
from motionttt.inference.windowed import (
    reconstruct_windowed, slice_observations, window_intervals,
)
from motionttt.models.motion_refiner import MotionRefiner, AdapterConfig


def fixture(t=72, n=6, moving_camera=False):
    times = 7. + torch.arange(t, dtype=torch.float64) / 30
    x = torch.linspace(-.45, .45, n)
    shape = torch.stack((x, .15 * torch.sin(x * 4), torch.zeros_like(x)), -1)
    elapsed = (times - times[0]).float()
    root = torch.stack((.08 * torch.sin(elapsed * 3),
                        .03 * torch.cos(elapsed * 2), 5. + .05 * torch.sin(elapsed)), -1)
    mesh = shape[None] + root[:, None]
    camera = torch.eye(4).repeat(t, 1, 1)
    if moving_camera:
        angle = .09 * elapsed
        c, s = torch.cos(angle), torch.sin(angle)
        camera[:, 0, 0] = c; camera[:, 0, 2] = s
        camera[:, 2, 0] = -s; camera[:, 2, 2] = c
        camera[:, 0, 3] = .02 * elapsed
    K = torch.tensor([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]]).repeat(t, 1, 1)
    camera_mesh = torch.einsum("tij,tnj->tni", camera[:, :3, :3], mesh) + camera[:, None, :3, 3]
    projected = torch.einsum("tij,tnj->tni", K, camera_mesh)
    uv = projected[..., :2] / projected[..., 2:]
    visible = torch.ones(t, n, dtype=torch.bool)
    visible[12:14, 0] = False  # Natural H: do not revive it when overlapping.
    features = torch.arange(t * 4, dtype=torch.float32).reshape(t, 4) / 100.
    return ObservationBundle(
        "window_fixture", "person", "single_source", uv, torch.full((t, n), .95),
        visible, K, camera, torch.tensor([640., 480.]).repeat(t, 1), times,
        torch.arange(1000, 1000 + t), torch.ones(t, dtype=torch.bool),
        torch.full((n,), 1. / n), features,
        tuple(f"/fixture/frame_{1000 + index}.png" for index in range(t)),
        torch.eye(n), {"protocol": "synthetic_math", "timestamps_verified": True,
                      "image_size_verified": True, "time_units": "seconds",
                      "reliability_source": "synthetic_fixture"},
    ).validate()


def configuration(obs, **kwargs):
    deployment = torch.zeros_like(obs.reliable_visible)
    deployment[22:25] = True
    deployment[51:53, :2] = True
    values = dict(protocol="synthetic_math", support_count=2,
                  support_seconds=(.1, .13), check_seconds=.1,
                  deployment_seconds=.1, deployment_mask=deployment,
                  mask_mode="temporal", min_context_points=4, min_target_points=1)
    values.update(kwargs)
    return EpisodeConfig(**values)


class RecordingProvider:
    def __init__(self, assert_first_camera=False):
        self.delegate = SyntheticMathProvider(depth=5.)
        self.calls = []
        self.assert_first_camera = assert_first_camera

    def fingerprint(self):
        return {"kind": "synthetic_math_fixture_only_v1",
                "delegate": self.delegate.fingerprint(),
                "assert_first_camera": self.assert_first_camera}

    def reconstruct(self, context, seed=0):
        if self.assert_first_camera:
            torch.testing.assert_close(context.T_camera_from_world[0],
                                       torch.eye(4), atol=2e-6, rtol=0)
        self.calls.append((int(seed), context.detached()))
        return self.delegate.reconstruct(context, seed=seed)


class RecordingRefiner(MotionRefiner):
    def __init__(self):
        super().__init__(AdapterConfig(num_vertices=6, width=8, temporal_layers=0,
                                       feature_dim=0, output_gate_init=.2))
        self.initial_states = []

    def initial_fast_weights(self, *, detach=False):
        state = super().initial_fast_weights(detach=detach)
        self.initial_states.append({name: value.detach().clone() for name, value in state.items()})
        return state


class StepResidualModel(torch.nn.Module):
    """Deliberately inconsistent absolute roots prove fusion ignores window roots."""
    def initial_fast_weights(self, *, detach=False):
        return {"fixture": torch.tensor(0.)}

    def forward(self, task, W=None):
        base = task.proposal
        steps = base.root_step.clone()
        steps[1:] += steps.new_tensor([.01, .02, 0.])
        roots = base.root0 + steps.cumsum(0) + 10000.
        mesh = base.centered_mesh + roots[:, None]
        return MotionPrediction(base.centered_mesh, steps, roots, mesh)


class WindowedInferenceProperties(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.obs = fixture()
        self.config = configuration(self.obs)
        self.adaptation = AdaptationConfig(test_steps=1, test_lr=.2,
            check_steps=(1,), improvement_threshold=1e9)

    def test_intervals_cover_tail_and_reject_bad_sizes(self):
        intervals = window_intervals(73, 24, 8)
        self.assertEqual(intervals[-1], (49, 73))
        covered = set()
        for start, stop in intervals:
            covered.update(range(start, stop))
        self.assertEqual(covered, set(range(73)))
        self.assertEqual(window_intervals(10, 24, 8), [(0, 10)])
        for args in ((5, 1, 0), (5, 4, 4), (5, 4, -1), (0, 4, 1)):
            with self.assertRaises(ValueError):
                window_intervals(*args)

    def test_slice_preserves_source_evidence_and_rebases_camera(self):
        obs = fixture(moving_camera=True)
        sliced = slice_observations(obs, 19, 43)
        for name in ("uv", "confidence", "K", "image_size", "timestamps",
                     "frame_ids", "frame_valid", "features", "reliable_visible"):
            torch.testing.assert_close(getattr(sliced, name), getattr(obs, name)[19:43],
                                       atol=0, rtol=0)
        self.assertEqual(sliced.rgb_paths, obs.rgb_paths[19:43])
        self.assertEqual(sliced.person_id, obs.person_id)
        self.assertEqual(sliced.source_group, obs.source_group)
        torch.testing.assert_close(sliced.T_camera_from_world[0], torch.eye(4),
                                   atol=2e-6, rtol=0)
        expected = obs.T_camera_from_world[19:43] @ torch.linalg.inv(obs.T_camera_from_world[19])
        torch.testing.assert_close(sliced.T_camera_from_world, expected, atol=0, rtol=0)
        torch.testing.assert_close(sliced.root_weights, obs.root_weights, atol=0, rtol=0)
        torch.testing.assert_close(sliced.joint_regressor, obs.joint_regressor, atol=0, rtol=0)

    def test_three_modes_share_masks_base_and_fallback_prediction(self):
        provider = RecordingProvider()
        model = RecordingRefiner()
        parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
        common = dict(episode_config=self.config, seed=7, window_length=24, window_overlap=8)
        with tempfile.TemporaryDirectory() as folder:
            cache = ProposalCache(folder)
            baseline = reconstruct_windowed(self.obs, provider, cache=cache, mode="baseline", **common)
            self.assertEqual(len(provider.calls), 1)
            static = reconstruct_windowed(self.obs, provider, model, cache=cache, mode="static", **common)
            self.assertEqual(len(provider.calls), 1, "Static must not compute any support/query proposal")
            adaptive = reconstruct_windowed(self.obs, provider, model, cache=cache, mode="ttt",
                                             adaptation_config=self.adaptation, **common)
            window_count = len(adaptive.window_trace)
            self.assertEqual(len(provider.calls), 1 + window_count * (self.config.support_count + 1))
            for other in (static, adaptive):
                for name in ("H", "O", "V"):
                    self.assertTrue(torch.equal(getattr(baseline, name), getattr(other, name)))
                self.assertEqual(baseline.base_task.cache_key, other.base_task.cache_key)
                self.assertEqual([item["final_cache_key"] for item in baseline.window_trace],
                                 [item["final_cache_key"] for item in other.window_trace])
            self.assertTrue(all(item["selected_step"] == 0 and item["fallback"]
                                for item in adaptive.window_trace))
            self.assertTrue(all(item["seed"] == 7 for item in adaptive.window_trace))
            self.assertTrue(all(item["fast_state_reset"] for item in adaptive.window_trace))
            self.assertTrue(all(item["updates"] for item in adaptive.window_trace))
            self.assertTrue(any(item["updates"][0]["relative_weight_distance"] > 0
                                for item in adaptive.window_trace))
            for name in ("centered_mesh", "root_step", "root_world", "mesh_world", "joints_world"):
                torch.testing.assert_close(getattr(static.prediction, name),
                                           getattr(adaptive.prediction, name), atol=0, rtol=0)
            self.assertEqual(len(model.initial_states), 2 * window_count)
            for state in model.initial_states:
                for name in state:
                    torch.testing.assert_close(state[name], model.initial_states[0][name], atol=0, rtol=0)
            before_calls = len(provider.calls)
            again = reconstruct_windowed(self.obs, provider, model, cache=cache, mode="ttt",
                                          adaptation_config=self.adaptation, **common)
            self.assertEqual(len(provider.calls), before_calls)
            torch.testing.assert_close(again.prediction.mesh_world, adaptive.prediction.mesh_world,
                                       atol=0, rtol=0)
            self.assertGreater(cache.hits, 0)
        self.assertTrue(model.training)
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, parameters[name], atol=0, rtol=0)
            self.assertTrue(value.requires_grad)
        self.assertFalse(adaptive.metadata["labels_read_for_updates"])
        self.assertEqual(adaptive.metadata["global_root_integration_count"], 1)
        self.assertEqual(adaptive.prediction.mesh_world.device, self.obs.uv.device)
        # Every provider call, including the global base, has sanitized H/M/V.
        for _, context in provider.calls:
            self.assertEqual(int(torch.count_nonzero(context.uv[~context.allowed])), 0)
            self.assertEqual(int(torch.count_nonzero(context.confidence[~context.allowed])), 0)
            hidden_frames = (~context.allowed).any(-1)
            self.assertEqual(int(torch.count_nonzero(context.features[hidden_frames])), 0)

    def test_query_cache_does_not_depend_on_hidden_target_values(self):
        model = RecordingRefiner()
        provider = RecordingProvider()
        common = dict(episode_config=self.config, adaptation_config=self.adaptation,
                      seed=5, window_length=24, window_overlap=8, mode="ttt")
        first = reconstruct_windowed(self.obs, provider, model, **common)
        # Obtain first window V exactly using a baseline on that single window;
        # use the published mask hash plus local target-selection helper to keep
        # this assertion about permission rather than numerical model behaviour.
        from motionttt.data.episodes import _prepare_deployment, _reserved_check
        deployed, _, H, O, _ = _prepare_deployment(self.obs, provider, self.config, 5, None)
        local = slice_observations(deployed, 0, 24)
        V = _reserved_check(O[:24], local, self.config, 5, strict=False)
        self.assertTrue(bool(V.any()))
        uv = self.obs.uv.clone()
        uv[:24][V] += 1.  # In-bounds, no confidence/reliability change.
        changed = dataclasses.replace(self.obs, uv=uv)
        second = reconstruct_windowed(changed, provider, model, **common)
        self.assertTrue(torch.equal(first.H, second.H))
        self.assertTrue(torch.equal(first.O, second.O))
        self.assertNotEqual(first.base_task.cache_key, second.base_task.cache_key)
        self.assertEqual(first.window_trace[0]["query_cache_key"], second.window_trace[0]["query_cache_key"])
        self.assertEqual(first.window_trace[0]["support_cache_keys"], second.window_trace[0]["support_cache_keys"])

    def test_dynamic_camera_rotates_step_residuals_and_integrates_once(self):
        obs = fixture(moving_camera=True)
        provider = RecordingProvider(assert_first_camera=True)
        result = reconstruct_windowed(obs, provider, StepResidualModel(),
                    episode_config=configuration(obs), seed=4,
                    window_length=32, window_overlap=16, mode="static")
        self.assertEqual(len(provider.calls), 1)
        base = result.base_task.proposal
        sums = torch.zeros_like(base.root_step)
        counts = torch.zeros(obs.uv.shape[0])
        for item in result.window_trace:
            start, stop = item["start"], item["stop"]
            length = stop - start
            weight = torch.sin(torch.linspace(0, torch.pi, length + 2)[1:-1]).square().clamp_min(1e-3)
            global_delta = torch.tensor([.01, .02, 0.]) @ obs.T_camera_from_world[start, :3, :3]
            sums[start + 1:stop] += global_delta * weight[1:, None]
            counts[start + 1:stop] += weight[1:]
        delta = torch.where(counts[:, None] > 0,
                            sums / counts[:, None].clamp_min(1e-12), torch.zeros_like(sums))
        expected_steps = base.root_step + delta
        torch.testing.assert_close(result.prediction.root_step, expected_steps, atol=2e-6, rtol=0)
        expected_roots = base.root0 + expected_steps.cumsum(0)
        torch.testing.assert_close(result.prediction.root_world, expected_roots, atol=3e-6, rtol=0)
        self.assertLess(float((result.prediction.root_world - base.root_world()).abs().max()), 2.)
        torch.testing.assert_close(result.prediction.mesh_world,
                                   result.prediction.centered_mesh + expected_roots[:, None],
                                   atol=3e-6, rtol=0)
        torch.testing.assert_close(result.prediction.joints_world, result.prediction.mesh_world,
                                   atol=0, rtol=0)

    def test_overlap_ttt_uses_camera_local_proposals_and_fresh_initial_state(self):
        obs = fixture(moving_camera=True)
        provider = RecordingProvider(assert_first_camera=True)
        model = RecordingRefiner()
        result = reconstruct_windowed(obs, provider, model,
                    episode_config=configuration(obs), adaptation_config=self.adaptation,
                    seed=9, window_length=24, window_overlap=8, mode="ttt")
        self.assertEqual(len(model.initial_states), len(result.window_trace))
        self.assertTrue(all(item["selected_step"] == 0 for item in result.window_trace))
        for _, context in provider.calls:
            torch.testing.assert_close(context.T_camera_from_world[0], torch.eye(4),
                                       atol=2e-6, rtol=0)

    def test_no_overlap_boundary_step_uses_shared_base(self):
        result = reconstruct_windowed(self.obs, RecordingProvider(), StepResidualModel(),
                    episode_config=self.config, seed=4,
                    window_length=24, window_overlap=0, mode="static")
        base = result.base_task.proposal
        for item in result.window_trace:
            if item["start"] > 0:
                index = item["start"]
                torch.testing.assert_close(result.prediction.root_step[index], base.root_step[index],
                                           atol=0, rtol=0)

    def test_insufficient_window_targets_fall_back_without_changing_masks(self):
        config = dataclasses.replace(self.config, check_seconds=20., deployment_seconds=0.)
        model = RecordingRefiner()
        provider = RecordingProvider()
        common = dict(episode_config=config, seed=11, window_length=24, window_overlap=8)
        static = reconstruct_windowed(self.obs, provider, model, mode="static", **common)
        adaptive = reconstruct_windowed(self.obs, provider, model, mode="ttt",
                                        adaptation_config=self.adaptation, **common)
        self.assertEqual(len(provider.calls), 2, "Only each run's full-clip base is needed")
        self.assertFalse(bool(static.V.any()))
        for name in ("H", "O", "V"):
            self.assertTrue(torch.equal(getattr(static, name), getattr(adaptive, name)))
        self.assertTrue(all(item["fallback"] and item["reason"] == "insufficient_window_observations"
                            for item in adaptive.window_trace))
        torch.testing.assert_close(static.prediction.mesh_world, adaptive.prediction.mesh_world,
                                   atol=0, rtol=0)

    def test_rgb_padding_unknown_time_and_labels_rejected(self):
        provider = RecordingProvider()
        with self.assertRaisesRegex(ValueError, "RGB"):
            reconstruct_windowed(self.obs, provider, episode_config=dataclasses.replace(
                self.config, protocol="rgb_occlusion"), mode="baseline")
        unknown = dataclasses.replace(self.obs, metadata={"timestamps_verified": False})
        with self.assertRaisesRegex(ValueError, "verified"):
            reconstruct_windowed(unknown, provider, episode_config=dataclasses.replace(
                self.config, protocol="released_2d_only"), mode="baseline")
        valid = self.obs.frame_valid.clone(); valid[-1] = False
        visible = self.obs.reliable_visible.clone(); visible[-1] = False
        times = self.obs.timestamps.clone(); times[-1] = float("nan")
        padded = dataclasses.replace(self.obs, frame_valid=valid,
                                     reliable_visible=visible, timestamps=times)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            reconstruct_windowed(padded, provider, episode_config=self.config, mode="baseline")
        with self.assertRaises(TypeError):
            reconstruct_windowed(self.obs, provider, episode_config=self.config,
                                 mode="baseline", labels=object())
        self.assertEqual(len(provider.calls), 0)


if __name__ == "__main__":
    unittest.main()
