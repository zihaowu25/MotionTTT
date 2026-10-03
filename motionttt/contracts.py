"""Typed, label-separated contracts for video-specific motion adaptation.

Tensor shapes use T real/padded frames, N surface points, J joints. Cameras map
world to camera; motion uses metres and per-frame root displacements.
"""
from __future__ import annotations
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Mapping, Protocol
import torch
from torch import Tensor


def _map(value, fn):
    if isinstance(value, Tensor):
        return fn(value)
    if is_dataclass(value):
        return replace(value, **{f.name: _map(getattr(value, f.name), fn) for f in fields(value)})
    if isinstance(value, list):
        return [_map(x, fn) for x in value]
    if isinstance(value, tuple):
        return tuple(_map(x, fn) for x in value)
    if isinstance(value, dict):
        return {k: _map(v, fn) for k, v in value.items()}
    return value


class TensorRecord:
    def to(self, device):
        return _map(self, lambda x: x.to(device))
    def detached(self):
        return _map(self, lambda x: x.detach().clone())


def _shape(value, shape, name):
    if not isinstance(value, Tensor) or tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name}: expected {shape}, got {getattr(value, 'shape', None)}")


def _bool(value, name):
    if value.dtype != torch.bool:
        raise ValueError(f"{name} must be bool")


def _finite(value, name):
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} has nonfinite values")


@dataclass(frozen=True)
class ClipIdentity:
    dataset: str
    video_id: str
    person_id: str
    source_motion_id: str | None = None


@dataclass(frozen=True)
class ObservationBundle(TensorRecord):
    clip_id: str
    person_id: str
    source_group: str
    uv: Tensor                         # [T,N,2], original image pixels
    confidence: Tensor                 # [T,N], normalized [0,1]
    reliable_visible: Tensor           # [T,N], independently screened evidence
    K: Tensor                          # [T,3,3]
    T_camera_from_world: Tensor         # [T,4,4]
    image_size: Tensor                  # [T,2], width, height
    timestamps: Tensor                 # [T], seconds, not fabricated from unknown FPS
    frame_ids: Tensor                   # [T], original source indices
    frame_valid: Tensor                 # [T], padding excluded
    root_weights: Tensor               # [N], declared fixed topology root regressor
    features: Tensor | None = None     # [T,F], must be rebuilt or cleared after hiding
    rgb_paths: tuple[str, ...] = ()
    joint_regressor: Tensor | None = None   # [J,N], fixed topology metadata
    metadata: dict | None = None
    feature_allowed: Tensor | None = None  # [T], pixel-mask permission, distinct from point reliability

    def validate(self):
        if self.uv.ndim != 3 or self.uv.shape[-1] != 2:
            raise ValueError("uv must be [T,N,2]")
        t,n,_ = self.uv.shape
        if t<1 or n<1 or not bool(self.frame_valid.any()):
            raise ValueError("Observation bundle requires real frames and points")
        for name,shape in {"confidence":(t,n),"reliable_visible":(t,n),
                           "K":(t,3,3),"T_camera_from_world":(t,4,4),
                           "image_size":(t,2),"timestamps":(t,),"frame_ids":(t,),
                           "frame_valid":(t,),"root_weights":(n,)}.items():
            _shape(getattr(self,name),shape,name)
        _bool(self.frame_valid,"frame_valid"); _bool(self.reliable_visible,"reliable_visible")
        if self.frame_ids.dtype not in (torch.int32,torch.int64):
            raise ValueError("frame_ids must be integer")
        for name in ("confidence","K","T_camera_from_world","image_size","root_weights"):
            _finite(getattr(self,name),name)
        if bool(((self.confidence < 0)|(self.confidence > 1)).any()):
            raise ValueError("confidence must be normalized to [0,1]")
        if bool((self.image_size <= 0).any()):
            raise ValueError("image_size must be positive")
        if bool((self.K[:,0,0]<=0).any()) or bool((self.K[:,1,1]<=0).any()):
            raise ValueError("Pinhole focal lengths must be positive")
        if not torch.allclose(self.K[:,2,:], self.K.new_tensor([0,0,1]).expand(t,3),atol=1e-5):
            raise ValueError("Expected a calibrated pinhole intrinsic matrix")
        rotation=self.T_camera_from_world[:,:3,:3]
        identity=torch.eye(3,device=rotation.device,dtype=rotation.dtype).expand(t,3,3)
        if not torch.allclose(rotation.transpose(-1,-2)@rotation,identity,atol=1e-4) or not torch.allclose(torch.linalg.det(rotation),rotation.new_ones(t),atol=1e-4):
            raise ValueError("Camera extrinsics must contain proper rigid rotations")
        if bool((self.reliable_visible & ~self.frame_valid[:,None]).any()):
            raise ValueError("Padding cannot be reliable")
        _finite(self.uv[self.reliable_visible],"reliable uv")
        _finite(self.timestamps[self.frame_valid],"real timestamps")
        pair = self.frame_valid[:-1] & self.frame_valid[1:]
        if bool((pair & ((self.timestamps[1:]-self.timestamps[:-1]) <= 0)).any()):
            raise ValueError("Real timestamps must increase")
        if not torch.allclose(self.T_camera_from_world[:,3,:],
                              self.T_camera_from_world.new_tensor([0,0,0,1]).expand(t,4),atol=1e-5):
            raise ValueError("Expected homogeneous world-to-camera transforms")
        if not torch.allclose(self.root_weights.sum(),self.root_weights.new_tensor(1.),atol=1e-4):
            raise ValueError("Root-regressor weights must sum to one")
        if self.features is not None:
            if self.features.ndim != 2 or self.features.shape[0] != t:
                raise ValueError("features must be [T,F]")
            _finite(self.features,"features")
        if self.feature_allowed is not None:
            _shape(self.feature_allowed,(t,),"feature_allowed"); _bool(self.feature_allowed,"feature_allowed")
            if bool((self.feature_allowed & ~self.frame_valid).any()):raise ValueError("Image features include padding")
            if self.features is not None and bool(torch.count_nonzero(self.features[~self.feature_allowed])):
                raise ValueError("Blocked RGB frame retains image features")
        if self.rgb_paths and len(self.rgb_paths) != t:
            raise ValueError("rgb_paths must contain one path per frame")
        if self.joint_regressor is not None:
            if self.joint_regressor.ndim != 2 or self.joint_regressor.shape[1] != n:
                raise ValueError("joint_regressor must be [J,N]")
            _finite(self.joint_regressor,"joint_regressor")
        return self


@dataclass(frozen=True)
class PermittedContext(TensorRecord):
    uv: Tensor
    confidence: Tensor
    allowed: Tensor
    K: Tensor
    T_camera_from_world: Tensor
    image_size: Tensor
    timestamps: Tensor
    frame_ids: Tensor
    frame_valid: Tensor
    root_weights: Tensor
    features: Tensor | None = None
    joint_regressor: Tensor | None = None

    feature_allowed: Tensor | None = None

    def validate(self):
        t,n=self.allowed.shape
        _bool(self.allowed,"allowed")
        _shape(self.uv,(t,n,2),"uv"); _shape(self.confidence,(t,n),"confidence")
        if bool((self.allowed & ~self.frame_valid[:,None]).any()):
            raise ValueError("Allowed mask includes padding")
        if bool(torch.count_nonzero(self.uv[~self.allowed])) or bool(torch.count_nonzero(self.confidence[~self.allowed])):
            raise ValueError("Hidden evidence remains in context")
        if self.feature_allowed is not None:
            _shape(self.feature_allowed,(t,),"feature_allowed"); _bool(self.feature_allowed,"feature_allowed")
            if bool((self.feature_allowed & (~self.frame_valid | ~self.allowed.any(-1))).any()):
                raise ValueError("Image feature permission lacks permitted real observations")
            if self.features is not None and bool(torch.count_nonzero(self.features[~self.feature_allowed])):
                raise ValueError("Blocked image features remain in context")
        _finite(self.uv,"sanitized uv"); _finite(self.confidence,"sanitized confidence")
        return self


@dataclass(frozen=True)
class MotionProposal(TensorRecord):
    centered_mesh: Tensor               # [T,N,3], declared root removed
    root_step: Tensor                   # [T,3], step[0] = 0
    root0: Tensor                       # [3]

    def root_world(self):
        return self.root0[None,:] + self.root_step.cumsum(0)
    def mesh_world(self):
        return self.centered_mesh + self.root_world()[:,None,:]
    def validate(self):
        if self.centered_mesh.ndim != 3 or self.centered_mesh.shape[-1] != 3:
            raise ValueError("centered_mesh must be [T,N,3]")
        t=self.centered_mesh.shape[0]
        _shape(self.root_step,(t,3),"root_step"); _shape(self.root0,(3,),"root0")
        for name in ("centered_mesh","root_step","root0"):
            _finite(getattr(self,name),name)
        if bool(torch.count_nonzero(self.root_step[0])):
            raise ValueError("First root_step must be zero")
        return self

    @classmethod
    def from_world_mesh(cls,mesh,root_weights):
        _finite(mesh,"mesh")
        root=torch.einsum("n,tnc->tc",root_weights,mesh)
        step=torch.cat((torch.zeros_like(root[:1]),root[1:]-root[:-1]),dim=0)
        return cls(mesh-root[:,None,:],step,root[0]).validate()


@dataclass(frozen=True)
class MotionPrediction(TensorRecord):
    centered_mesh: Tensor
    root_step: Tensor
    root_world: Tensor
    mesh_world: Tensor
    joints_world: Tensor | None = None


@dataclass(frozen=True)
class MaskedTask(TensorRecord):
    proposal: MotionProposal
    context: PermittedContext
    cache_key: str
    protocol: str

    def validate(self):
        self.proposal.validate(); self.context.validate()
        if self.proposal.centered_mesh.shape[:2] != self.context.allowed.shape:
            raise ValueError("Proposal/context dimensions disagree")
        return self


@dataclass(frozen=True)
class RecoveryTargets(TensorRecord):
    uv: Tensor
    confidence: Tensor
    K: Tensor
    T_camera_from_world: Tensor
    image_size: Tensor
    timestamps: Tensor
    frame_ids: Tensor
    frame_valid: Tensor

    @classmethod
    def from_observations(cls,obs):
        return cls(**{f.name:getattr(obs,f.name).detach().clone() for f in fields(cls)})


@dataclass(frozen=True)
class MotionLabels(TensorRecord):
    mesh_world: Tensor
    label_valid: Tensor                 # [T,N]
    root_world: Tensor | None = None     # [T,3]
    root_valid: Tensor | None = None     # [T]
    joints_world: Tensor | None = None   # [T,J,3]
    joint_valid: Tensor | None = None    # [T,J]

    def validate(self):
        if self.mesh_world.ndim != 3 or self.mesh_world.shape[-1] != 3:
            raise ValueError("Label mesh must be [T,N,3]")
        t,n,_=self.mesh_world.shape
        _shape(self.label_valid,(t,n),"label_valid"); _bool(self.label_valid,"label_valid")
        _finite(self.mesh_world[self.label_valid],"valid labels")
        if self.root_world is not None:
            _shape(self.root_world,(t,3),"root_world")
            if self.root_valid is None:raise ValueError("root_valid required with root labels")
            _shape(self.root_valid,(t,),"root_valid");_bool(self.root_valid,"root_valid")
            _finite(self.root_world[self.root_valid],"valid root labels")
        if self.joints_world is not None:
            j=self.joints_world.shape[1]
            _shape(self.joints_world,(t,j,3),"joints_world")
            if self.joint_valid is None:raise ValueError("joint_valid required with joint labels")
            _shape(self.joint_valid,(t,j),"joint_valid");_bool(self.joint_valid,"joint_valid")
            _finite(self.joints_world[self.joint_valid],"valid joint labels")
        return self


@dataclass(frozen=True)
class RecoveryTask(TensorRecord):
    task: MaskedTask
    target_mask: Tensor                 # M


@dataclass(frozen=True)
class Episode(TensorRecord):
    support: list[RecoveryTask]
    query_task: MaskedTask
    final_task: MaskedTask
    targets: RecoveryTargets
    H: Tensor
    O: Tensor
    V: Tensor
    labels: MotionLabels | None = None

    @property
    def A(self):
        return self.O & ~self.V
    def validate(self):
        for name in ("H","O","V"):
            _bool(getattr(self,name),name)
        if bool((self.H & self.O).any()) or bool((self.V & ~self.O).any()):
            raise ValueError("Invalid H/O/V mask relationships")
        if not torch.equal(self.query_task.context.allowed,self.A):
            raise ValueError("Query task must keep V hidden")
        if not torch.equal(self.final_task.context.allowed,self.O):
            raise ValueError("Final task must restore all O")
        for recovery in self.support:
            m=recovery.target_mask
            if not bool(m.any()) or bool((m & ~self.A).any()):
                raise ValueError("M must be a nonempty subset of A")
            if not torch.equal(recovery.task.context.allowed,self.A & ~m):
                raise ValueError("Support task must hide V and M")
            recovery.task.validate()
        self.query_task.validate();self.final_task.validate()
        if self.labels is not None:self.labels.validate()
        return self


@dataclass(frozen=True)
class AdaptationMasks(TensorRecord):
    deployment_missing: Tensor
    reliable_visible: Tensor
    reserved_check: Tensor
    recovery_target: Tensor


class MaskedMotionProvider(Protocol):
    def reconstruct(self, context: PermittedContext, seed: int = 0) -> MotionProposal: ...


class MotionAdapter(Protocol):
    def __call__(self, task: MaskedTask, W: Mapping[str,Tensor] | None = None) -> MotionPrediction: ...
