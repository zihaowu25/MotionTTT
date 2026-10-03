"""RGB observation plugin boundary: mask pixels first, then call frozen extractor.

The API can execute a configured real extractor. No detector or dense surface
correspondences are fabricated when its checkpoint or plugin is unavailable.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import fcntl
import os
import zipfile
import zlib
import importlib
import json
import random
import cv2
import numpy as np
import torch
from torch import Tensor
from motionttt.contracts import ObservationBundle

@dataclass(frozen=True)
class ExtractedEvidence:
    uv: Tensor
    confidence: Tensor
    features: Tensor | None
    reliable_visible: Tensor
    reliability_source: str

@dataclass(frozen=True)
class FixedImageRectangle:
    """Normalized, predefined image rectangle; never drawn from a hidden target."""
    xyxy: tuple[float,float,float,float]
    first_frame: int = 0
    stop_frame: int | None = None

    def validate(self):
        x0,y0,x1,y1 = self.xyxy
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Fixed image rectangle must be normalized xyxy")
        if self.first_frame < 0 or (self.stop_frame is not None and self.stop_frame <= self.first_frame):
            raise ValueError("Invalid rectangle interval")
        return self

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()

class MaskedRGBExtractor:
    """Trusted plugin taking only already-masked RGB and calibration metadata.

    Any structural hiding additionally removes the full RGB frame: there is no
    verified vertex-to-pixel visibility map yet. This conservative protocol must
    not be reported as local visual-occlusion implementation.
    """
    def __init__(self, plugin, *, version: str, resources: dict[str,str],
                 rectangles=(), conservative_full_frame=True, cache_root=None):
        if not version or not callable(plugin):
            raise ValueError("A callable real extractor and version are required")
        self.plugin=plugin; self.version=version
        self.rectangles=tuple(r.validate() for r in rectangles)
        self.conservative_full_frame=bool(conservative_full_frame)
        self.resources={}
        for name,path in resources.items():
            path=Path(path)
            if not path.is_file():raise FileNotFoundError(f"Missing extractor resource {name}: {path}")
            self.resources[name]={"path":str(path.resolve()),"sha256":_sha(path)}
        if isinstance(plugin,torch.nn.Module):
            plugin.eval()
            for parameter in plugin.parameters():parameter.requires_grad_(False)
        module=importlib.import_module(plugin.__class__.__module__ if not hasattr(plugin,"__module__") else plugin.__module__)
        module_file=getattr(module,"__file__",None)
        self.source_sha256=_sha(module_file) if module_file and Path(module_file).is_file() else None
        self.cache_root=None
        self.cache_hits=0; self.cache_misses=0; self.plugin_calls=0
        self.last_cache_key=None; self.last_cache_hit=False
        self.set_cache_root(cache_root)

    @classmethod
    def from_plugin(cls, plugin_spec, *, version, resources, options=None, **kwargs):
        if ":" not in plugin_spec:raise ValueError("Extractor plugin must be module:factory")
        module_name,name=plugin_spec.split(":",1)
        try:factory=getattr(importlib.import_module(module_name),name)
        except (ImportError,AttributeError) as error:raise RuntimeError("Configured RGB extractor plugin is unavailable") from error
        plugin=factory(resources=resources,**(options or {}))
        return cls(plugin,version=version,resources=resources,**kwargs)

    def set_cache_root(self, cache_root):
        """Enable a classified evidence cache, or disable it with None.

        Statistics remain cumulative. Changing the directory is not a change
        to the extractor computation and is deliberately absent from its key.
        """
        self.cache_root=None if cache_root is None else Path(cache_root).expanduser().resolve()
        if self.cache_root is not None:
            self.cache_root.mkdir(parents=True,exist_ok=True)
        self.last_cache_key=None; self.last_cache_hit=False
        return self

    def fingerprint(self):
        # The plugin owns compute-affecting modes/calibration/reliability
        # settings. A generic callback without this API relies on its explicit
        # version + module/resource SHA contract.
        plugin_fingerprint=None
        for name in ("fingerprint","configuration_fingerprint"):
            callback=getattr(self.plugin,name,None)
            if callable(callback):
                plugin_fingerprint=callback()
                if not isinstance(plugin_fingerprint,dict):
                    raise TypeError("Extractor plugin fingerprint must be a closed JSON dictionary")
                plugin_fingerprint=json.loads(json.dumps(plugin_fingerprint,sort_keys=True,allow_nan=False))
                break
        plugin_type=type(self.plugin) if not hasattr(self.plugin,"__qualname__") else self.plugin
        return {"extractor_version":self.version,
                "resources":{name:{"sha256":record["sha256"]} for name,record in self.resources.items()},
                "source_sha256":self.source_sha256,
                "plugin_type":plugin_type.__module__+"."+plugin_type.__qualname__,
                "plugin_configuration":plugin_fingerprint,
                "rectangles":[r.__dict__ for r in self.rectangles],
                "conservative_full_frame":self.conservative_full_frame,
                "masking_version":3,
                "local_visual_occlusion_validated":False}

    @staticmethod
    def _tensor_record(value):
        value=value.detach().cpu().contiguous()
        return {"shape":list(value.shape),"dtype":str(value.dtype),
                "sha256":hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}

    def _evidence_key(self,rgb,obs,allowed,seed):
        # Never hash original UV/conf/features, paths, clip identity, reliability
        # targets or arbitrary observation metadata. Pixels have ALREADY been
        # masked. Fixed topology/camera/time conventions are declared contracts.
        tensors={"K":obs.K,"T_camera_from_world":obs.T_camera_from_world,
                 "image_size":obs.image_size,"timestamps":obs.timestamps,
                 "frame_ids":obs.frame_ids,"frame_valid":obs.frame_valid,
                 "root_weights":obs.root_weights,"joint_regressor":obs.joint_regressor,
                 "allowed_mask":allowed}
        conventions={"camera":"world_to_camera","root":"fixed_weighted_surface_root",
                     "displacement":"metres_per_stored_frame_interval"}
        metadata=obs.metadata or {}
        for name in ("coordinate_system","root_convention","joint_convention","time_units"):
            if name in metadata:
                if not isinstance(metadata[name],str):
                    raise TypeError("Evidence cache convention fields must be declared strings")
                conventions[name]=metadata[name]
        payload={"schema_version":1,"masked_rgb":self._tensor_record(rgb),
                 "calibration":{name:None if tensor is None else self._tensor_record(tensor)
                                for name,tensor in tensors.items()},
                 "conventions":conventions,"seed":int(seed),"extractor":self.fingerprint()}
        encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        return hashlib.sha256(encoded).hexdigest(),json.loads(encoded)

    @staticmethod
    def _validate_evidence(evidence,shape):
        if not isinstance(evidence,ExtractedEvidence):
            raise TypeError("Extractor must return ExtractedEvidence")
        t,n=shape
        for name,expected in (("uv",(t,n,2)),("confidence",(t,n)),("reliable_visible",(t,n))):
            value=getattr(evidence,name)
            if not isinstance(value,Tensor) or tuple(value.shape)!=expected:
                raise ValueError("Extractor topology differs; dense correspondences cannot be invented or expanded from sparse keypoints")
        for name in ("uv","confidence"):
            value=getattr(evidence,name)
            if value.dtype not in (torch.float16,torch.float32,torch.float64) or not bool(torch.isfinite(value).all()):
                raise ValueError("Extracted "+name+" must be finite floating evidence")
        if evidence.reliable_visible.dtype!=torch.bool:
            raise ValueError("Extracted reliable_visible must be bool")
        if bool(((evidence.confidence<0)|(evidence.confidence>1)).any()):
            raise ValueError("Extracted confidence must be normalized to [0,1]")
        if evidence.features is not None:
            feature=evidence.features
            if not isinstance(feature,Tensor) or feature.ndim!=2 or feature.shape[0]!=t:
                raise ValueError("Extracted features must be [T,F]")
            if feature.dtype not in (torch.float16,torch.float32,torch.float64) or not bool(torch.isfinite(feature).all()):
                raise ValueError("Extracted features must be finite floating evidence")
        if not isinstance(evidence.reliability_source,str) or not evidence.reliability_source or len(evidence.reliability_source)>4096:
            raise ValueError("Extractor must identify its independent reliability screen")
        return evidence

    def _call_plugin(self,rgb,calibration,shape,seed):
        devices=[torch.cuda.current_device()] if torch.cuda.is_initialized() else []
        python_rng=random.getstate();numpy_rng=np.random.get_state()
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(seed));random.seed(int(seed));np.random.seed(int(seed) % (2**32))
                self.plugin_calls+=1
                with torch.no_grad():evidence=self.plugin(rgb,calibration)
        finally:
            random.setstate(python_rng);np.random.set_state(numpy_rng)
        return self._validate_evidence(evidence,shape)

    def _read_evidence(self,path,manifest,key,payload,shape):
        expected_names={"uv","confidence","features","reliable_visible","reliability_source"}
        try:
            info=json.loads(manifest.read_text())
            expected_info={"schema_version","cache_key","fingerprint","evidence_sha256","arrays",
                           "features_present","contains_labels","cached_components"}
            if set(info)!=expected_info or info["schema_version"]!=1:
                raise RuntimeError("Unsupported masked evidence cache schema")
            if info["cache_key"]!=key or info["fingerprint"]!=payload:
                raise RuntimeError("Masked evidence cache fingerprint mismatch")
            if info["contains_labels"] is not False or info["cached_components"]!=["frozen_masked_rgb_evidence"]:
                raise RuntimeError("Unexpected masked evidence cache contents")
            if type(info["features_present"]) is not bool:
                raise RuntimeError("Invalid feature presence marker")
            if _sha(path)!=info["evidence_sha256"]:
                raise RuntimeError("Masked evidence cache integrity SHA mismatch")
            with zipfile.ZipFile(path) as archive:
                names=archive.namelist()
                if len(names)!=len(expected_names) or set(names)!={name+".npy" for name in expected_names}:
                    raise RuntimeError("Unexpected NPZ fields; labels/learned outputs cannot be cached")
                if archive.testzip() is not None:
                    raise RuntimeError("Masked evidence cache CRC failed")
            with np.load(path,allow_pickle=False) as values:
                if set(values.files)!=expected_names:
                    raise RuntimeError("Unexpected masked evidence NPZ arrays")
                arrays={name:values[name].copy() for name in expected_names}
            records={name:{"shape":list(value.shape),"dtype":str(value.dtype)}
                     for name,value in arrays.items()}
            if records!=info["arrays"]:
                raise RuntimeError("Masked evidence cache array shape/dtype mismatch")
            source=arrays.pop("reliability_source")
            if source.shape!=() or source.dtype.kind!="U":
                raise RuntimeError("Masked evidence reliability source must be a Unicode scalar")
            if not info["features_present"]:
                if arrays["features"].shape!=(shape[0],0) or arrays["features"].dtype!=np.float32:
                    raise RuntimeError("Invalid absent-feature sentinel")
                arrays["features"]=None
            evidence=ExtractedEvidence(
                uv=torch.from_numpy(arrays["uv"]),
                confidence=torch.from_numpy(arrays["confidence"]),
                reliable_visible=torch.from_numpy(arrays["reliable_visible"]),
                features=None if arrays["features"] is None else torch.from_numpy(arrays["features"]),
                reliability_source=str(source.item()))
            return self._validate_evidence(evidence,shape)
        except (OSError,ValueError,TypeError,KeyError,zipfile.BadZipFile,zlib.error,EOFError) as error:
            raise RuntimeError("Malformed masked evidence cache; explicit repair/recompute required") from error

    def _write_evidence(self,path,manifest,key,payload,evidence,shape):
        arrays={name:getattr(evidence,name).detach().cpu().contiguous().numpy()
                for name in ("uv","confidence","reliable_visible")}
        arrays["features"]=(np.zeros((shape[0],0),dtype=np.float32) if evidence.features is None
                            else evidence.features.detach().cpu().contiguous().numpy())
        arrays["reliability_source"]=np.asarray(evidence.reliability_source)
        temporary=path.with_name(path.name+f".{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream,**arrays)
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        info={"schema_version":1,"cache_key":key,"fingerprint":payload,
              "evidence_sha256":_sha(path),
              "arrays":{name:{"shape":list(value.shape),"dtype":str(value.dtype)}
                        for name,value in arrays.items()},
              "features_present":evidence.features is not None,"contains_labels":False,
              "cached_components":["frozen_masked_rgb_evidence"]}
        temporary=manifest.with_name(manifest.name+f".{os.getpid()}.tmp")
        with temporary.open("w") as stream:
            json.dump(info,stream,sort_keys=True,indent=2,allow_nan=False)
            stream.write("\n");stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,manifest)

    def _extract_evidence(self,rgb,obs,allowed,calibration,seed):
        shape=tuple(allowed.shape)
        self.last_cache_key=None; self.last_cache_hit=False
        if self.cache_root is None:
            return self._call_plugin(rgb,calibration,shape,seed)
        key,payload=self._evidence_key(rgb,obs,allowed,seed)
        self.last_cache_key=key
        path=self.cache_root/(key+".npz");manifest=self.cache_root/(key+".json")
        with (self.cache_root/(key+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.exists() or manifest.exists():
                if not path.is_file() or not manifest.is_file():
                    raise RuntimeError("Incomplete masked evidence cache; explicit repair/recompute required")
                evidence=self._read_evidence(path,manifest,key,payload,shape)
                self.cache_hits+=1;self.last_cache_hit=True
            else:
                evidence=self._call_plugin(rgb,calibration,shape,seed)
                self._write_evidence(path,manifest,key,payload,evidence,shape)
                self.cache_misses+=1
        return evidence

    def extract(self, obs: ObservationBundle, allowed: Tensor, forced_missing: Tensor | None = None, seed=0):
        obs.validate()
        if not obs.rgb_paths:raise FileNotFoundError("RGB protocol requires real decoded frame paths")
        if allowed.dtype != torch.bool or allowed.shape != obs.confidence.shape:
            raise ValueError("allowed must be bool [T,N]")
        if bool((allowed & ~obs.reliable_visible).any()) or bool((allowed & ~obs.frame_valid[:,None]).any()):
            raise ValueError("RGB permission must be a subset of reliable real observations")
        frames=[]
        for index,path in enumerate(obs.rgb_paths):
            if not bool(obs.frame_valid[index]):
                width,height=[int(v) for v in obs.image_size[index].tolist()]
                frames.append(np.zeros((height,width,3),dtype=np.uint8))
                continue
            image=cv2.imread(str(path),cv2.IMREAD_COLOR)
            if image is None:raise FileNotFoundError(f"Cannot decode RGB frame: {path}")
            width,height=[int(v) for v in obs.image_size[index].tolist()]
            if image.shape[:2] != (height,width):raise ValueError("RGB frame and calibrated image size disagree")
            frames.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        if len({frame.shape for frame in frames}) != 1:
            raise ValueError("This plugin entry requires constant frame resolution")
        rgb=torch.from_numpy(np.stack(frames)).clone()
        for rectangle in self.rectangles:
            x0,y0,x1,y1=rectangle.xyxy; h,w=rgb.shape[1:3]
            stop=len(rgb) if rectangle.stop_frame is None else min(rectangle.stop_frame,len(rgb))
            rgb[rectangle.first_frame:stop,int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]=0
        affected=(obs.reliable_visible & ~allowed).any(-1).cpu()
        if forced_missing is not None:
            if forced_missing.shape != allowed.shape or forced_missing.dtype != torch.bool:
                raise ValueError("forced_missing must be bool [T,N]")
            affected |= forced_missing.any(-1).cpu()
        if bool(affected.any()):
            if not self.conservative_full_frame:
                raise RuntimeError("Local visual hiding requires verified mask-to-evidence coverage; use conservative full-frame removal")
            rgb[affected]=0
        # The plugin never receives paths, original uv/feature arrays, MotionLabels,
        # GT crops or hidden 3D geometry. Fixed calibration remains available.
        calibration={"K":obs.K.detach().cpu(),"image_size":obs.image_size.detach().cpu(),
                     "frame_ids":obs.frame_ids.detach().cpu(),"frame_valid":obs.frame_valid.detach().cpu(),
                     "allowed_mask":allowed.detach().cpu(),"seed":int(seed)}
        evidence=self._extract_evidence(rgb,obs,allowed,calibration,int(seed))
        device=obs.uv.device
        feature_allowed = allowed.any(-1) & obs.frame_valid & ~affected.to(device)
        safe_features = None if evidence.features is None else torch.where(
            feature_allowed[:,None],evidence.features.to(device),torch.zeros_like(evidence.features.to(device)))
        candidate=replace(obs,uv=evidence.uv.to(device),confidence=evidence.confidence.to(device),
                          features=safe_features,feature_allowed=feature_allowed if safe_features is not None else None,
                          reliable_visible=evidence.reliable_visible.to(device) & allowed & obs.frame_valid[:,None],
                          rgb_paths=(),metadata={**(obs.metadata or {}),"reliability_source":evidence.reliability_source,
                                                "extraction_protocol":"conservative_full_frame_rgb",
                                                "extractor":self.fingerprint()}).detached().validate()
        # Black-frame hallucinations are never permitted as actual observations.
        blocked=torch.zeros_like(allowed)
        for rectangle in self.rectangles:
            x0,y0,x1,y1=rectangle.xyxy
            width,height=obs.image_size.unbind(-1)
            uv=candidate.uv
            inside=(uv[...,0]>=x0*width[:,None]) & (uv[...,0]<x1*width[:,None]) & (uv[...,1]>=y0*height[:,None]) & (uv[...,1]<y1*height[:,None])
            stop=len(obs.frame_ids) if rectangle.stop_frame is None else min(rectangle.stop_frame,len(obs.frame_ids))
            blocked[rectangle.first_frame:stop] |= inside[rectangle.first_frame:stop]
        valid=allowed & ~affected.to(device)[:,None] & ~blocked & candidate.reliable_visible
        return replace(candidate,uv=torch.where(valid[...,None],candidate.uv,torch.zeros_like(candidate.uv)),
                       confidence=torch.where(valid,candidate.confidence,torch.zeros_like(candidate.confidence)),
                       reliable_visible=valid).validate()
