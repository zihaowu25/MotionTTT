"""Independent window adaptation with one shared frozen full-clip final proposal.

The global deployment mask is sampled once. Each window gets fresh permitted
support/query proposals and fresh W0; the shared proposal is final-only. Window
pose/step residuals are rotated into the original reference before fusion and
one global root integration. This initial protocol rejects RGB re-extraction and
padding rather than silently changing their masking semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import torch
from torch import Tensor

from motionttt.contracts import (
    ObservationBundle, Episode, RecoveryTargets, RecoveryTask, MaskedTask,
    MotionProposal, MotionPrediction,
)
from motionttt.data.episodes import (
    EpisodeConfig, InsufficientObservations, TaskBuilder,
    _prepare_deployment, _reserved_check, _sample,
)
from motionttt.backbones.proposal_cache import task_fingerprint, tensor_fingerprint
from motionttt.observations.corruption import permitted_context
from motionttt.inference.adaptation import adapt_episode, static_prediction, AdaptationConfig
from motionttt.inference.reconstruction import fuse_window_residuals

SUPPORTED_PROTOCOLS = frozenset({
    "synthetic_math", "released_2d_only", "released_feature_frame_drop",
})


@dataclass(frozen=True)
class WindowedResult:
    prediction: MotionPrediction
    window_trace: list[dict]
    H: Tensor
    O: Tensor
    V: Tensor
    base_task: MaskedTask
    metadata: dict


def window_intervals(num_frames: int, window_length: int, window_overlap: int):
    """Cover every real frame; a final full window may overlap more than requested."""
    if any(isinstance(x, bool) or not isinstance(x, int)
           for x in (num_frames, window_length, window_overlap)):
        raise TypeError("Window sizes must be integers")
    if num_frames < 1 or window_length < 2 or not 0 <= window_overlap < window_length:
        raise ValueError("Require T>=1, window_length>=2 and 0<=overlap<length")
    if num_frames <= window_length:
        return [(0, num_frames)]
    starts = list(range(0, num_frames - window_length + 1, window_length - window_overlap))
    tail = num_frames - window_length
    if starts[-1] != tail:
        starts.append(tail)
    return [(start, start + window_length) for start in starts]


def slice_observations(obs: ObservationBundle, start: int, stop: int, *,
                       first_camera_reference: bool = True) -> ObservationBundle:
    """Slice closed evidence without inventing times, frame IDs, features or paths.

    With rebasing, coordinates are expressed in the original camera at start;
    K/UV stay in the same image coordinates and timestamps stay in source seconds.
    """
    from dataclasses import replace
    if not isinstance(obs, ObservationBundle):
        raise TypeError("Only a label-free ObservationBundle can be sliced")
    obs.validate()
    t = obs.uv.shape[0]
    if not 0 <= start < stop <= t:
        raise ValueError("Invalid observation interval")
    camera = obs.T_camera_from_world[start:stop].detach().clone()
    if first_camera_reference:
        camera = camera @ torch.linalg.inv(obs.T_camera_from_world[start])
    names = ("uv", "confidence", "reliable_visible", "K", "image_size", "timestamps",
             "frame_ids", "frame_valid")
    values = {name: getattr(obs, name)[start:stop].detach().clone() for name in names}
    metadata = dict(obs.metadata or {})
    metadata["source_window"] = {"clip_id": obs.clip_id, "start": start, "stop": stop,
                                 "first_camera_reference": bool(first_camera_reference)}
    return replace(obs, **values, clip_id=f"{obs.clip_id}::window[{start}:{stop}]",
                   T_camera_from_world=camera,
                   features=None if obs.features is None else obs.features[start:stop].detach().clone(),
                   feature_allowed=None if obs.feature_allowed is None else obs.feature_allowed[start:stop].detach().clone(),
                   rgb_paths=tuple(obs.rgb_paths[start:stop]) if obs.rgb_paths else (),
                   metadata=metadata).validate()


def _prediction_from_proposal(proposal, regressor=None):
    roots = proposal.root_world()
    mesh = proposal.centered_mesh + roots[:, None]
    joints = None if regressor is None else torch.einsum("jn,tnc->tjc", regressor.to(mesh), mesh)
    return MotionPrediction(proposal.centered_mesh, proposal.root_step, roots, mesh, joints)


def _base_slice(base, start, stop, global_to_local):
    rotation = global_to_local[:3, :3].to(base.centered_mesh)
    translation = global_to_local[:3, 3].to(base.centered_mesh)
    pose = base.centered_mesh[start:stop] @ rotation.T
    step = base.root_step[start:stop] @ rotation.T
    step = torch.cat((torch.zeros_like(step[:1]), step[1:]), dim=0)
    root0 = base.root_world()[start] @ rotation.T + translation
    return MotionProposal(pose, step, root0).detached().validate()


def _global_prediction(prediction, global_to_local, joint_regressor):
    inverse = torch.linalg.inv(global_to_local).to(prediction.centered_mesh)
    rotation, translation = inverse[:3, :3], inverse[:3, 3]
    pose = prediction.centered_mesh @ rotation.T
    step = prediction.root_step @ rotation.T
    roots = prediction.root_world @ rotation.T + translation
    mesh = pose + roots[:, None]
    joints = None if joint_regressor is None else torch.einsum(
        "jn,tnc->tjc", joint_regressor.to(mesh), mesh)
    return MotionPrediction(pose, step, roots, mesh, joints).detached()


class _SharedFinalProvenance:
    """Fingerprint-only record; cannot be called for a recovery proposal."""
    def __init__(self, base_key, interval, transform):
        self.record = {"kind": "shared_global_final_proposal_v1",
                       "full_clip_base_key": base_key,
                       "interval": list(interval),
                       "global_to_local": tensor_fingerprint(transform)}

    def fingerprint(self):
        return self.record


def _shared_final_task(local_obs, local_base, base_key, interval, transform, H, O, V,
                       protocol, seed):
    context = permitted_context(local_obs, O, protocol)
    provenance = _SharedFinalProvenance(base_key, interval, transform)
    masks = {name: tensor_fingerprint(mask) for name, mask in (("H", H), ("O", O), ("V", V))}
    key, _ = task_fingerprint(context, provenance, int(seed) + 3000, protocol,
                              {"final_only": True, "body_time_masks": masks})
    # No call or cache wrapper can accidentally hand the full-clip proposal to
    # support/query. The only task receiving this shared slice is final.
    return MaskedTask(local_base, context, key, protocol).validate()


def _window_episode(local_obs, provider, config, cache, seed, H, O, V, final_task):
    if config.support_count < 1 or not config.support_seconds or config.check_seconds <= 0:
        raise ValueError("TTT requires positive support_count, durations and check_seconds")
    if int(O.sum()) < config.min_context_points + 2 * config.min_target_points:
        raise InsufficientObservations("Insufficient window evidence for support/check partition")
    if not bool(V.any()):
        raise InsufficientObservations("No independent reserved observations in this window")
    A = O & ~V
    builder = TaskBuilder(local_obs, provider, cache, config.protocol,
                          episode_masks={"H": H, "O": O, "V": V})
    rng = random.Random(int(seed))
    support = []
    for index in range(config.support_count):
        seconds = rng.choice(tuple(config.support_seconds))
        try:
            M = _sample(A, local_obs, config, seconds, int(seed) + 100 + index)
        except ValueError as error:
            raise InsufficientObservations(str(error)) from error
        support.append(RecoveryTask(builder.make(A & ~M, seed=int(seed) + 1000 + index), M))
    query = builder.make(A, seed=int(seed) + 2000)
    return Episode(support, query, final_task, RecoveryTargets.from_observations(local_obs),
                   H, O, V, labels=None).validate()


def _validate_window_prediction(prediction, proposal):
    if not isinstance(prediction, MotionPrediction):
        raise TypeError("Window model must return MotionPrediction")
    t, n, _ = proposal.centered_mesh.shape
    for name, shape in (("centered_mesh", (t, n, 3)), ("root_step", (t, 3)),
                        ("root_world", (t, 3)), ("mesh_world", (t, n, 3))):
        value = getattr(prediction, name)
        if tuple(value.shape) != shape or value.device != proposal.centered_mesh.device:
            raise ValueError(f"Window {name} has an incompatible shape/device")
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"Window {name} has nonfinite values")
    if bool(torch.count_nonzero(prediction.root_step[0])):
        raise ValueError("Window root_step[0] must be zero")


def reconstruct_windowed(
    observations: ObservationBundle, provider, model=None, *, episode_config=None,
    adaptation_config=None, recovery_config=None, cache=None, seed=0,
    window_length=120, window_overlap=30, mode="ttt", extractor=None,
) -> WindowedResult:
    """Reconstruct one clip with independent W and one deployment mask.

    mode: baseline (frozen proposal), static (adapter W0), or ttt (independent
    window updates/check selection). No labels argument exists. Real episodes
    retain the existing verified-time/image-size and reliability gates.

    The frozen final baseline is computed once from full-clip O. Consequently
    this is offline windowed adaptation, not a streaming backbone implementation.
    Support/query see only window-local permitted evidence, with separate
    backbone/cache calls. RGB masking requires a separate coherent window
    extractor protocol and is explicitly unsupported here.
    """
    if not isinstance(observations, ObservationBundle):
        raise TypeError("Window inference accepts only label-free observations")
    observations.validate()
    config = episode_config or EpisodeConfig()
    if config.protocol not in SUPPORTED_PROTOCOLS or extractor is not None:
        raise ValueError("Window inference currently supports only synthetic/released evidence; RGB window re-extraction is not implemented")
    if mode not in ("baseline", "static", "ttt"):
        raise ValueError("mode must be baseline, static or ttt")
    if mode != "baseline" and model is None:
        raise ValueError("Static/TTT window inference requires a model")
    if not bool(observations.frame_valid.all()):
        raise ValueError("Window inference requires an unpadded clip; compact real frames with their original timestamps/frame_ids first")
    intervals = window_intervals(observations.uv.shape[0], window_length, window_overlap)
    if mode == "ttt":
        (adaptation_config or AdaptationConfig()).validate()
    # A single shared deployment screen fixes D/H/O before any window/mode task.
    cleaned, _, H, O, D = _prepare_deployment(observations, provider, config, int(seed), None)
    base_builder = TaskBuilder(cleaned, provider, cache, config.protocol,
                               episode_masks={"H": H, "O": O, "V": torch.zeros_like(O)})
    base_task = base_builder.make(O, seed=int(seed) + 3000)
    V_union = torch.zeros_like(O)
    trace, predictions = [], []

    for index, (start, stop) in enumerate(intervals):
        local_obs = slice_observations(cleaned, start, stop)
        transform = observations.T_camera_from_world[start].detach().clone()
        local_H, local_O = H[start:stop].clone(), O[start:stop].clone()
        # Do not screen/simulate deployment again: time-boundary speed checks and
        # random body masks must not change the whole-clip deployment permission.
        if not torch.equal(local_obs.reliable_visible, local_O):
            raise RuntimeError("Window reliability disagrees with fixed deployment O")
        V = (_reserved_check(local_O, local_obs, config, int(seed), strict=False)
             if config.check_seconds > 0 else torch.zeros_like(local_O))
        V_union[start:stop] |= V
        local_base = _base_slice(base_task.proposal, start, stop, transform)
        final_task = _shared_final_task(
            local_obs, local_base, base_task.cache_key, (start, stop), transform,
            local_H, local_O, V, config.protocol, int(seed))
        item = {"index": index, "start": start, "stop": stop,
                "frame_id_start": int(local_obs.frame_ids[0]),
                "frame_id_end_inclusive": int(local_obs.frame_ids[-1]),
                "seed": int(seed), "fast_state_reset": mode != "baseline",
                "selected_step": 0, "fallback": False, "reason": mode,
                "initial_score": None, "best_score": None, "updates": [],
                "H_count": int(local_H.sum()), "O_count": int(local_O.sum()),
                "V_count": int(V.sum()), "V_mask": tensor_fingerprint(V),
                "final_cache_key": final_task.cache_key,
                "query_cache_key": None, "support_cache_keys": [],
                "support_target_masks": []}
        if mode == "baseline":
            prediction = _prediction_from_proposal(local_base, local_obs.joint_regressor)
        elif mode == "static":
            prediction = static_prediction(model, final_task).detached()
        else:
            try:
                episode = _window_episode(local_obs, provider, config, cache, int(seed),
                                          local_H, local_O, V, final_task)
                result = adapt_episode(episode, model, adaptation_config, recovery_config)
                prediction = result.prediction.detached()
                item.update(selected_step=result.selected_step, fallback=result.fallback,
                            reason=result.reason, initial_score=result.initial_score,
                            best_score=result.best_score, updates=result.trace,
                            adaptation_seconds=result.seconds,
                            query_cache_key=episode.query_task.cache_key,
                            support_cache_keys=[task.task.cache_key for task in episode.support],
                            support_target_masks=[tensor_fingerprint(task.target_mask) for task in episode.support])
            except InsufficientObservations as error:
                prediction = static_prediction(model, final_task).detached()
                item.update(fallback=True, reason="insufficient_window_observations",
                            detail=str(error))
        _validate_window_prediction(prediction, local_base)
        if mode != "baseline":
            predictions.append((start, stop, _global_prediction(
                prediction, transform, observations.joint_regressor)))
        trace.append(item)

    # Baseline returns its original proposal exactly, avoiding numerical round
    # trips through window cameras. Other modes fuse residuals and integrate once.
    prediction = (_prediction_from_proposal(base_task.proposal, observations.joint_regressor)
                  if mode == "baseline" else fuse_window_residuals(
                      base_task.proposal, predictions, observations.root_weights,
                      observations.joint_regressor))
    metadata = {
        "window_protocol": "shared_global_final_proposal_v1", "mode": mode,
        "evidence_protocol": config.protocol, "window_length": window_length,
        "window_overlap": window_overlap, "window_count": len(intervals),
        "seed_per_window": int(seed), "deployment_sampled_once": True,
        "deployment_mask": tensor_fingerprint(D), "H_mask": tensor_fingerprint(H),
        "O_mask": tensor_fingerprint(O), "V_union_mask": tensor_fingerprint(V_union),
        "full_clip_base_cache_key": base_task.cache_key,
        "final_proposal_scope": "full_clip_O_shared_slices",
        "support_query_proposal_scope": "window_local_allowed_only",
        "labels_read_for_updates": False, "global_root_integration_count": 1,
        "backbone_streaming": False, "rgb_window_masking_supported": False,
        "padded_windows_supported": False,
    }
    return WindowedResult(prediction.detached(), trace, H.detach(), O.detach(),
                          V_union.detach(), base_task, metadata)
