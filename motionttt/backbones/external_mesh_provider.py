"""Isolated released-backbone integration and explicitly synthetic math provider."""
from pathlib import Path
import importlib
import json
import subprocess
import sys
import numpy as np
import torch
from motionttt.contracts import ObservationBundle, PermittedContext, MotionProposal
from motionttt.backbones.proposal_cache import file_sha256

class SyntheticMathProvider:
    """Pinhole interpolation fixture only; not a video reconstruction model."""
    def __init__(self,depth=5.0):
        if depth<=0:raise ValueError("Synthetic fixture depth must be positive")
        self.depth=float(depth);self.calls=0
    def fingerprint(self):
        return {"kind":"synthetic_math_only","version":1,"depth":self.depth,
                "real_video_reconstruction":False,"checkpoint_sha256":None}
    @torch.no_grad()
    def reconstruct(self,context:PermittedContext,seed=0):
        context.validate();self.calls+=1
        uv=context.uv.clone();t,n,_=uv.shape
        real_times=context.timestamps[context.frame_valid]
        if not len(real_times):raise ValueError("Synthetic fixture has no real frames")
        time=torch.where(context.frame_valid,context.timestamps,real_times[-1])
        for point in range(n):
            indices=(context.allowed[:,point] & (context.confidence[:,point]>0)).nonzero().flatten()
            if not len(indices):
                raise ValueError("Synthetic fixture cannot interpolate a point with no permitted observation")
            observed_time=time[indices]
            position=torch.searchsorted(observed_time,time).clamp(0,len(indices)-1)
            previous=(position-1).clamp_min(0)
            right=indices[position];left=indices[previous]
            interval=(time[right]-time[left])
            alpha=torch.where(interval>0,(time-time[left])/interval.clamp_min(1e-12),torch.zeros_like(time)).clamp(0,1)
            interpolated=uv[left,point]+alpha[:,None]*(uv[right,point]-uv[left,point])
            uv[:,point]=interpolated
        pixel=torch.cat((uv,torch.ones_like(uv[...,:1])),dim=-1)
        ray=pixel @ torch.linalg.inv(context.K).transpose(-1,-2)
        camera_points=ray*(self.depth/ray[...,2:].clamp_min(1e-8))
        world_from_camera=torch.linalg.inv(context.T_camera_from_world)
        world=camera_points @ world_from_camera[:,:3,:3].transpose(-1,-2)+world_from_camera[:,None,:3,3]
        return MotionProposal.from_world_mesh(world,context.root_weights).detached()

class ExternalMeshProvider:
    def __init__(self,upstream_root,checkpoint_root,steps=50,confidence_scale=100.0,
                 cs_guidance=100.0,ws_guidance=(1.0,200.0,0.0),cutoff_freq=0.2,
                 device="cuda"):
        self.upstream_root=Path(upstream_root).resolve()
        self.checkpoint_root=Path(checkpoint_root).resolve()
        if steps<=0 or confidence_scale<=0:raise ValueError("Invalid backbone sampling configuration")
        self.steps=int(steps);self.confidence_scale=float(confidence_scale)
        self.cs_guidance=float(cs_guidance);self.ws_guidance=tuple(float(x) for x in ws_guidance)
        self.cutoff_freq=float(cutoff_freq);self.device=torch.device(device)
        if self.device.type!="cuda" or not torch.cuda.is_available():
            raise RuntimeError("This released backbone integration requires an exposed CUDA GPU")
        self._resources={}
        for stage in ("duomo_cam","duomo_world"):
            for name in ("checkpoint.pt","config.yaml"):
                path=self.checkpoint_root/stage/name
                if not path.is_file():raise FileNotFoundError(f"Missing released backbone resource: {path}")
                self._resources[f"{stage}/{name}"]={"path":str(path),"sha256":file_sha256(path)}
        self.upstream_commit=subprocess.check_output(["git","-C",str(self.upstream_root),"rev-parse","HEAD"],text=True).strip()
        tracked_diff=subprocess.check_output(["git","-C",str(self.upstream_root),"diff","HEAD","--","src"],text=True)
        if tracked_diff.strip():raise RuntimeError("External reconstruction source has unrecorded edits")
        existing=sys.modules.get("src")
        if existing is not None and hasattr(existing,"__file__"):
            if not Path(existing.__file__).resolve().is_relative_to(self.upstream_root):
                raise RuntimeError("Another external src package is loaded; use a separate integration process")
        sys.path.insert(0,str(self.upstream_root))
        upstream=importlib.import_module("src.models.duomo_diffusion")
        # All algorithms stay upstream. Only optional SMPL-conversion utilities
        # are bypassed for the released sparse-mesh output.
        class MeshOnly(upstream.Mesh_Motion_Diffusion):
            def create_utilities(self,device):pass
        self.model=MeshOnly(str(self.checkpoint_root/"duomo_cam"),str(self.checkpoint_root/"duomo_world"),device=str(self.device))
        for network in (self.model.cs_model,self.model.ws_model):
            network.eval()
            for parameter in network.parameters():parameter.requires_grad_(False)
            if any(parameter.requires_grad for parameter in network.parameters()):
                raise RuntimeError("Backbone parameter freeze failed")
        self.calls=0

    def fingerprint(self):
        return {"kind":"external_released_mesh","upstream_root":str(self.upstream_root),
                "upstream_commit":self.upstream_commit,"resources":self._resources,
                "steps":self.steps,"confidence_scale":self.confidence_scale,
                "confidence_codec":"p=raw_inverse_variance/(raw_inverse_variance+scale)",
                "confidence_primary_source":"src/models/dense2d/regressor.py:conf=1/(2*sigma2)",
                "cs_guidance":self.cs_guidance,"ws_guidance":list(self.ws_guidance),
                "cutoff_freq":self.cutoff_freq,"body_height_protocol":"unknown (-1)",
                "include_smpl":False,"adapter_version":2,
                "evidence_gate":"allowed & confidence>0 & finite_uv","torch":torch.__version__}

    def reconstruct(self,context:PermittedContext,seed=0):
        context.validate()
        if context.allowed.shape[1]!=595:
            raise ValueError("Released backbone requires actual 595 surface correspondences")
        if context.features is not None and context.features.shape[-1] % 1024:
            raise ValueError("Released PHMR token features must preserve 1024-dimensional token layout")
        if context.features is None:
            raise ValueError("Released backbone requires actual image features; missing features cannot be fabricated")
        if not torch.allclose(context.T_camera_from_world[0],torch.eye(4,device=context.uv.device,dtype=context.uv.dtype),atol=1e-4):
            raise ValueError("External mesh contract requires the first-camera reference frame")
        c=context.to(self.device)
        if bool((c.confidence[c.allowed]>=1).any()):
            raise ValueError("Bounded inverse-variance confidence must be strictly below one")
        raw=self.confidence_scale*c.confidence/(1-c.confidence).clamp_min(torch.finfo(c.confidence.dtype).eps)
        points=torch.cat((c.uv,raw[...,None]),dim=-1)
        evidence=c.allowed & (c.confidence>0) & torch.isfinite(c.uv).all(-1) & c.frame_valid[:,None]
        points=torch.where(evidence[...,None],points,torch.zeros_like(points))
        # Frame visibility and guidance derive only from permitted dense points,
        # never original VitPose/box conditions or complete-input predictions.
        visible=evidence.any(-1)&c.frame_valid
        batch={"lo6d_mesh2d":points[None].float(),"imgfeat":c.features.reshape(len(c.frame_ids),-1,1024)[None].float(),
               "cam_k":c.K[None].float(),
               "cam_motion":torch.linalg.inv(c.T_camera_from_world)[None,:,:3,:].float(),
               "valid_frame":visible[None].float(),"body_height":torch.tensor([-1.],device=self.device)}
        with torch.random.fork_rng(devices=[self.device.index or torch.cuda.current_device()]):
            torch.manual_seed(int(seed))
            # Upstream DDIM guidance retains its input-gradient implementation;
            # backbone parameters remain frozen and no adapter graph is cached.
            result=self.model.reconstruct_motion(batch,steps=self.steps,
                       cs_guide_scale=self.cs_guidance,ws_guide_scale=list(self.ws_guidance),
                       cutoff_freq=self.cutoff_freq,include_smpl=False)
        self.calls+=1
        mesh=result["pred_lod6_world"].to(context.uv.device).detach()
        return MotionProposal.from_world_mesh(mesh,context.root_weights.to(mesh)).detached()

def released_observation_bundle(row,upstream_root,*,image_size=None,confidence_scale=100.0,
                                timestamps=None,allow_frame_index_debug=False,image_size_verified=False):
    """Released RICH conditions, explicitly diagnostic and separate from labels.

    DKP confidence is unbounded inverse variance. The bounded reversible codec
    is explicit configuration, not a claimed official probability range.
    """
    from motionttt.data.diagnostics import load_observations
    from motionttt.data.geometry import first_camera_reference
    arrays=load_observations(row)
    points=torch.from_numpy(arrays["lo6d_mesh2d"]).float()
    if points.shape[-1]!=3 or points.shape[1]!=595:raise ValueError("Expected released dense 595-point evidence")
    raw=points[...,-1]
    if not torch.isfinite(raw).all() or bool((raw<0).any()):raise ValueError("Invalid raw inverse-variance score")
    if confidence_scale<=0:raise ValueError("confidence_scale must be positive")
    confidence=raw/(raw+float(confidence_scale))
    frame_ids=torch.from_numpy(arrays["frame_ids"]).long()
    valid=torch.from_numpy(arrays["frame_valid"]).bool()
    t=len(frame_ids)
    if timestamps is None:
        if not allow_frame_index_debug:
            raise ValueError("Released subset has unknown FPS; supply verified timestamps or explicitly request frame-index core diagnostics")
        time=frame_ids.double();verified=False;units="source frame index (not seconds)"
    else:
        time=torch.as_tensor(timestamps,dtype=torch.float64)
        if time.shape!=(t,):raise ValueError("Verified timestamps must match source frames")
        verified=True;units="seconds (caller-verified source)"
    if image_size is None:
        if "image_size" not in arrays:
            raise ValueError("Image dimensions are not recorded; explicit independently sourced dimensions are required")
        size=torch.from_numpy(arrays["image_size"]).float()
    else:
        size=torch.as_tensor(image_size,dtype=torch.float32)
    if size.ndim==1:size=size.expand(t,2).clone()
    def camera_array(name):
        x=torch.from_numpy(np.asarray(arrays[name])).float()
        return x.expand(t,*x.shape).clone() if x.ndim==2 else x
    calibration=camera_array("cam_k")
    ext=camera_array("cam_ext")
    reference=first_camera_reference(ext).float()
    world_to_camera=torch.linalg.inv(reference)
    topology=Path(upstream_root)/"src/assets/lod6_to_joints.pt"
    joint=torch.load(topology,map_location="cpu",weights_only=False)
    if joint.is_sparse:joint=joint.to_dense()
    joint=joint.float();root=joint[12].clone()
    root=root/root.sum()
    visibility=(raw>10)&valid[:,None]
    return ObservationBundle(
        clip_id=row["clip_id"],person_id=row.get("source_key","released_person"),
        source_group=row["source_group"],uv=points[...,:2].clone(),confidence=confidence,
        reliable_visible=visibility,K=calibration,T_camera_from_world=world_to_camera,
        image_size=size,timestamps=time,frame_ids=frame_ids,frame_valid=valid,
        root_weights=root,features=torch.from_numpy(arrays["features"]).float().reshape(t,-1),
        joint_regressor=joint,metadata={
            "protocol":"released_feature_diagnostic","timestamps_verified":verified,
            "time_units":units,"training_eligible":False,"has_rgb":False,
            "reliability_source":"released_inverse_variance_threshold_only_diagnostic",
            "reliability_is_diagnostic":True,"confidence_scale":float(confidence_scale),
            "confidence_codec":"raw/(raw+scale)","raw_confidence_min":float(raw.min()),
            "raw_confidence_max":float(raw.max()),"camera_source":"released_benchmark_calibration",
            "observation_source_sha256":row.get("observation_sha256"),
            "topology_sha256":file_sha256(topology),
            "image_size_verified":bool(image_size_verified or "image_size" in arrays),
            "image_size_source":"released array" if "image_size" in arrays and image_size is None else "explicit caller dimension; not inferred from principal point",
            "original_feature_shape":list(arrays["features"].shape),
            "feature_layout":"flattened actual token dimensions; external provider restores tokens of width 1024"}).validate()
