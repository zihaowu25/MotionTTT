"""Deployment -> reliable evidence -> reserved check -> recovery task banks.

Labels are held only by Episode. Builders and providers accept closed observation
contracts, and each hidden task rebuilds its own frozen proposal.
"""
from dataclasses import dataclass, replace
import random
import torch
from torch import Tensor
from motionttt.contracts import (ObservationBundle, MotionLabels, Episode, RecoveryTargets,
                                 RecoveryTask, MaskedTask)
from motionttt.observations.reliability import ReliabilityConfig, reliable_mask
from motionttt.observations.corruption import (PROTOCOLS, sanitize_observations,
    permitted_context, sample_structured_mask, assert_feature_permission)
from motionttt.observations.extraction import MaskedRGBExtractor
from motionttt.backbones.proposal_cache import task_fingerprint, tensor_fingerprint

@dataclass(frozen=True)
class EpisodeConfig:
    protocol: str = "released_feature_frame_drop"
    support_count: int = 4
    support_seconds: tuple[float,...] = (0.5,1.0)
    check_seconds: float = 0.25
    deployment_seconds: float = 0.0
    mask_mode: str = "mixed"
    body_parts: Tensor | None = None
    deployment_mask: Tensor | None = None
    min_context_points: int = 4
    min_target_points: int = 1
    max_sampling_attempts: int = 32
    allow_diagnostic_visibility: bool = False
    min_confidence: float = 0.1
    max_speed_pixels_per_second: float | None = None
    local_band: str = "upper"
    pixel_margin: float = 2.0

class InsufficientObservations(ValueError):
    """Valid observations cannot support the requested recovery/check task."""

class TaskBuilder:
    def __init__(self,observations,provider,cache=None,protocol="released_feature_frame_drop",
                 extractor=None,episode_masks=None,rgb_deployment_mask=None):
        if not isinstance(observations,ObservationBundle):
            raise TypeError("TaskBuilder accepts observations only; never a raw sample containing labels")
        observations.validate()
        if protocol not in PROTOCOLS:raise ValueError("Unknown evidence protocol")
        if protocol == "rgb_local_occlusion":
            raise ValueError("Local RGB tasks require explicit pixel plans; use the local task builder")
        if protocol=="rgb_occlusion" and not isinstance(extractor,MaskedRGBExtractor):
            raise RuntimeError("RGB tasks require a real configured MaskedRGBExtractor; released-feature hiding is a different protocol")
        if type(provider).__name__=="SyntheticMathProvider" and protocol!="synthetic_math":
            raise ValueError("SyntheticMathProvider is restricted to synthetic_math fixtures")
        self.observations=observations.detached()
        self.provider=provider;self.cache=cache;self.protocol=protocol
        self.extractor=extractor
        self.episode_masks=episode_masks or {}
        self.rgb_deployment_mask=rgb_deployment_mask
        if rgb_deployment_mask is not None:
            if rgb_deployment_mask.dtype!=torch.bool or rgb_deployment_mask.shape!=observations.confidence.shape:
                raise ValueError("rgb_deployment_mask must be bool [T,N]")

    def make(self,allowed,seed=0):
        source=self.observations
        if self.protocol=="rgb_occlusion":
            evidence=self.extractor.extract(source,allowed,forced_missing=self.rgb_deployment_mask,seed=int(seed)+10)
            # Permission remains the exact episode A\M. Newly absent evidence has
            # zero confidence/uv; it does not expand permission to detector guesses.
            source=replace(evidence,reliable_visible=allowed.detach().clone())
        context=permitted_context(source,allowed,self.protocol)
        assert_feature_permission(context,self.protocol)
        identity={"clip_id":self.observations.clip_id,"person_id":self.observations.person_id,
                  "source_group":self.observations.source_group}
        provenance=self.observations.metadata or {}
        metadata={"identity":identity,"camera_source":provenance.get("camera_source","declared_calibration"),
                  "time_units":provenance.get("time_units","seconds"),
                  "timestamps_verified":provenance.get("timestamps_verified"),
                  "observation_source_sha256":provenance.get("observation_source_sha256"),
                  "observation_extractor_version":provenance.get("observation_extractor_version"),
                  "reliability_source":provenance.get("reliability_source"),
                  "reliability_is_diagnostic":provenance.get("reliability_is_diagnostic",False),
                  "masker_version":1}
        masks=dict(self.episode_masks)
        if "O" in masks and "V" in masks:
            masks["M"]=(masks["O"] & ~masks["V"]) & ~allowed
        masks["allowed"]=allowed
        metadata["body_time_masks"]={name:tensor_fingerprint(mask) for name,mask in masks.items()}
        if self.extractor is not None:
            metadata["extractor"]=self.extractor.fingerprint()
        if self.cache is None:
            key,_=task_fingerprint(context,self.provider,seed,self.protocol,metadata)
            with torch.no_grad():
                proposal=self.provider.reconstruct(context.detached(),seed=int(seed)).detached()
        else:
            proposal,key=self.cache.get_or_compute(context,self.provider,seed=int(seed),
                                                  protocol=self.protocol,metadata=metadata)
        return MaskedTask(proposal,context,key,self.protocol).validate()

def _sample(available,obs,config,seconds,seed,mode=None):
    timestamps=obs.timestamps
    # Padding times need not be finite. They are never selected or targets.
    real_times=timestamps[obs.frame_valid]
    if not len(real_times):raise ValueError("Episode has no real frames")
    safe_time=torch.where(obs.frame_valid,timestamps,real_times[-1])
    return sample_structured_mask(available,safe_time,float(seconds),seed=seed,
               body_parts=config.body_parts,mode=mode or config.mask_mode,
               min_context_points=config.min_context_points,
               min_target_points=config.min_target_points,
               max_attempts=config.max_sampling_attempts)

def _prepare_deployment(obs,provider,config,seed,extractor):
    """Shared deployment construction for adaptation and matched static controls."""
    if not isinstance(obs,ObservationBundle):
        raise TypeError("Episode input must be the label-free ObservationBundle")
    obs.validate()
    if config.protocol not in PROTOCOLS:raise ValueError("Unknown episode protocol")
    if config.deployment_seconds<0:raise ValueError("deployment_seconds cannot be negative")
    metadata=obs.metadata or {}
    if config.protocol=="synthetic_math":
        if metadata.get("protocol")!="synthetic_math":
            raise ValueError("Synthetic math tasks require an explicitly tagged generated fixture")
    elif metadata.get("timestamps_verified") is not True:
        raise ValueError("Real recovery episodes require verified second timestamps; frame-index diagnostics are core-proposal only")
    if metadata.get("image_size_verified") is False and config.protocol!="synthetic_math":
        raise ValueError("Real episodes require verified image dimensions for normalized recovery losses")
    if config.protocol=="rgb_occlusion" and not isinstance(extractor,MaskedRGBExtractor):
        raise RuntimeError("RGB episode construction requires a configured masked-RGB extractor callback")
    reliability=ReliabilityConfig(config.min_confidence,config.max_speed_pixels_per_second,
                                  config.allow_diagnostic_visibility)
    initial=reliable_mask(obs,reliability)
    explicit=torch.zeros_like(initial)
    if config.deployment_mask is not None:
        if config.deployment_mask.dtype!=torch.bool or config.deployment_mask.shape!=initial.shape:
            raise ValueError("Deployment mask must be bool [T,N]")
        explicit |= config.deployment_mask.to(initial.device)
    if config.deployment_seconds>0:
        mode="temporal" if config.protocol=="rgb_occlusion" else config.mask_mode
        try:explicit |= _sample(initial,obs,config,config.deployment_seconds,int(seed)+1,mode)
        except ValueError as error:raise InsufficientObservations(str(error)) from error
    H=~initial | explicit
    deployment_allowed=initial & ~explicit
    # Natural H already exists in the real video. Add only artificial deployment
    # D as an RGB eraser; every H entry remains permanently zero in uv/confidence.
    if config.protocol=="rgb_occlusion":
        deployed=extractor.extract(replace(obs,reliable_visible=initial),deployment_allowed,
                                  forced_missing=explicit,seed=int(seed)+10)
        deployed=replace(deployed,rgb_paths=obs.rgb_paths)
    else:
        deployed=sanitize_observations(replace(obs,reliable_visible=initial),
                                      deployment_allowed,config.protocol)
    O=reliable_mask(deployed,reliability) & ~H
    cleaned=sanitize_observations(replace(deployed,reliable_visible=O),O,config.protocol)
    targets=RecoveryTargets.from_observations(cleaned)
    # Raw paths are only privately retained by the builder. They never enter the
    # PermittedContext or adapter. Each callback reapplies D and the current M/V.
    if config.protocol=="rgb_occlusion":
        cleaned=replace(cleaned,rgb_paths=obs.rgb_paths)
    return cleaned,targets,H,O,explicit

def _reserved_check(O,cleaned,config,seed,strict=True):
    mode="temporal" if config.protocol=="rgb_occlusion" else config.mask_mode
    try:return _sample(O,cleaned,config,config.check_seconds,int(seed)+2,mode)
    except ValueError as error:
        if strict:raise InsufficientObservations(str(error)) from error
        return torch.zeros_like(O)

def _builder(cleaned,provider,cache,config,extractor,H,O,V,explicit):
    return TaskBuilder(cleaned,provider,cache,config.protocol,extractor,
                       episode_masks={"H":H,"O":O,"V":V},rgb_deployment_mask=explicit)

def make_final_task(obs,provider,config=None,cache=None,seed=0,extractor=None):
    """Build a matched final static task without support/query backbone forwards.

    When a reserved check cannot be sampled, V is empty and the static task still
    runs on all O. A provider with no permitted evidence may explicitly fail.
    """
    config=config or EpisodeConfig()
    if config.protocol == "rgb_local_occlusion":
        from .local_episodes import make_local_final_task
        return make_local_final_task(obs,provider,config,extractor=extractor,cache=cache,seed=seed)
    cleaned,targets,H,O,explicit=_prepare_deployment(obs,provider,config,seed,extractor)
    V=_reserved_check(O,cleaned,config,seed,strict=False) if config.check_seconds>0 else torch.zeros_like(O)
    builder=_builder(cleaned,provider,cache,config,extractor,H,O,V,explicit)
    final=builder.make(O,seed=int(seed)+3000)
    return final,targets,H,O,V

def build_episode(obs,provider,config=None,labels=None,cache=None,seed=0,extractor=None):
    config=config or EpisodeConfig()
    if config.protocol == "rgb_local_occlusion":
        from .local_episodes import build_local_episode
        return build_local_episode(obs,provider,config,extractor=extractor,cache=cache,
                                   seed=seed,labels=labels)[0]
    if config.support_count<1 or not config.support_seconds or config.check_seconds<=0:
        raise ValueError("A recovery episode requires support durations and a reserved check")
    cleaned,targets,H,O,explicit=_prepare_deployment(obs,provider,config,seed,extractor)
    if int(O.sum())<config.min_context_points+2*config.min_target_points:
        raise InsufficientObservations("Insufficient reliable deployment evidence for support/check partition")
    V=_reserved_check(O,cleaned,config,seed)
    A=O & ~V
    builder=_builder(cleaned,provider,cache,config,extractor,H,O,V,explicit)
    rng=random.Random(int(seed))
    support=[]
    for index in range(config.support_count):
        seconds=rng.choice(tuple(config.support_seconds))
        mode="temporal" if config.protocol=="rgb_occlusion" else config.mask_mode
        try:M=_sample(A,cleaned,config,seconds,int(seed)+100+index,mode)
        except ValueError as error:raise InsufficientObservations(str(error)) from error
        support.append(RecoveryTask(builder.make(A & ~M,seed=int(seed)+1000+index),M))
    query=builder.make(A,seed=int(seed)+2000)
    final=builder.make(O,seed=int(seed)+3000)
    # Labels are attached only after every model task/proposal has been made.
    if labels is not None:
        if not isinstance(labels,MotionLabels):raise TypeError("Labels must be the separate MotionLabels contract")
        labels.validate()
        if labels.mesh_world.shape[:2]!=O.shape:raise ValueError("Labels and observations disagree")
    return Episode(support,query,final,targets,H,O,V,labels).validate()
