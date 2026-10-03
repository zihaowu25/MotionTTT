"""Portable numerical motion, explicit coordinates, and separate adaptation trace."""
from pathlib import Path
from dataclasses import fields
import json,os
import numpy as np
import torch


def save_prediction(directory,prediction,observations,metadata=None,adaptation=None,observed_mask=None,deployment_missing=None,reserved_check=None):
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    arrays={name:getattr(prediction,name).detach().cpu().numpy()
            for name in ("mesh_world","centered_mesh","root_world","root_step")}
    if prediction.joints_world is not None:arrays["joints_world"]=prediction.joints_world.detach().cpu().numpy()
    arrays.update({name:getattr(observations,name).detach().cpu().numpy()
                   for name in ("timestamps","frame_ids","frame_valid")})
    mask=observations.reliable_visible if observed_mask is None else observed_mask
    if mask.shape!=observations.reliable_visible.shape or mask.dtype!=torch.bool:
        raise ValueError("Output observation mask must be bool [T,N]")
    arrays["observed_mask"]=mask.detach().cpu().numpy()
    for name,value in (("deployment_missing",deployment_missing),("reserved_check",reserved_check)):
        if value is not None:
            if value.shape!=mask.shape or value.dtype!=torch.bool:raise ValueError("Output masks must be bool [T,N]")
            arrays[name]=value.detach().cpu().numpy()
    if not all(np.isfinite(a).all() for name,a in arrays.items() if name!="timestamps" and np.issubdtype(a.dtype,np.number)) or not np.isfinite(arrays["timestamps"][arrays["frame_valid"]]).all():
        raise FloatingPointError("Cannot export nonfinite motion")
    temporary=root/"motion.partial.npz"
    np.savez_compressed(temporary,**arrays);os.replace(temporary,root/"motion.npz")
    record={"schema_version":1,"clip_id":observations.clip_id,"person_id":observations.person_id,
            "source_group":observations.source_group,"units":"metres","root_step":"per-frame displacement; do not multiply by dt",
            "coordinate_system":(observations.metadata or {}).get("coordinate_system",(observations.metadata or {}).get("world_reference","declared_world_frame")),
            "frame_time_source":(observations.metadata or {}).get("timestamp_source","prepared_timestamps"),
            "topology":(observations.metadata or {}).get("topology","declared_point_topology"),
            "observations_protocol":(observations.metadata or {}).get("protocol"),
            "metadata":metadata or {}}
    (root/"metadata.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    if adaptation is not None:
        trace={f.name:getattr(adaptation,f.name) for f in fields(adaptation) if f.name!="prediction"}
        (root/"adaptation.json").write_text(json.dumps(trace,indent=2,allow_nan=False)+"\n")
    return root/"motion.npz"


def load_prediction(path,device="cpu"):
    from motionttt.contracts import MotionPrediction
    with np.load(path,allow_pickle=False) as data:
        values={name:torch.from_numpy(data[name].copy()).to(device)
                for name in ("centered_mesh","root_step","root_world","mesh_world")}
        values["joints_world"]=torch.from_numpy(data["joints_world"].copy()).to(device) if "joints_world" in data else None
    return MotionPrediction(**values)
