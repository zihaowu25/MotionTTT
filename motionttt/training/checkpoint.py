"""Checkpoint only at outer-update boundaries, including reproducible RNG."""
from pathlib import Path
import os,random
import numpy as np
import torch


def rng_state():
    state=np.random.get_state()
    return {"python":random.getstate(),"numpy":{"name":state[0],"keys":state[1].tolist(),
            "position":state[2],"has_gauss":state[3],"cached_gauss":state[4]},
            "torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n=state["numpy"]
    np.random.set_state((n["name"],np.asarray(n["keys"],dtype=np.uint32),n["position"],n["has_gauss"],n["cached_gauss"]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"])!=torch.cuda.device_count():
            raise ValueError("Resume GPU count differs from checkpoint")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path,model,optimizer,step,config,provenance):
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    state={"schema_version":1,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
           "step":int(step),"config":config,"provenance":provenance,"rng":rng_state(),
           "boundary":"completed_outer_update","episode_fast_state_saved":False}
    temp=target.with_suffix(target.suffix+".partial")
    torch.save(state,temp);os.replace(temp,target)


def load_checkpoint(path,model,optimizer=None,expected_provenance=None,restore_random_state=False):
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state.get("schema_version")!=1 or state.get("boundary")!="completed_outer_update":
        raise ValueError("Unsupported checkpoint or unsafe episode boundary")
    if expected_provenance is not None and state["provenance"]!=expected_provenance:
        raise ValueError("Checkpoint provenance differs from current dataset/config/code")
    model.load_state_dict(state["model"],strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
        # torch optimizer.load_state_dict moves states to each parameter device.
    if restore_random_state:restore_rng(state["rng"])
    return state
