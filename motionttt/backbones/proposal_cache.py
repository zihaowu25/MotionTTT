"""Content-addressed cache for frozen proposals, never learned adapter features."""
from dataclasses import fields
from pathlib import Path
import fcntl
import hashlib
import json
import os
import numpy as np
import torch
from motionttt.contracts import PermittedContext, MotionProposal
from motionttt.observations.corruption import assert_feature_permission

SCHEMA_VERSION = 1

def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()

def tensor_fingerprint(value):
    value=value.detach().cpu().contiguous()
    return {"shape":list(value.shape),"dtype":str(value.dtype),
            "sha256":hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()}

def context_fingerprint(context):
    context.validate()
    return {field.name: None if getattr(context,field.name) is None
            else tensor_fingerprint(getattr(context,field.name))
            for field in fields(context)}

def provider_fingerprint(provider, require_provenance=False):
    if hasattr(provider,"fingerprint"):
        return provider.fingerprint()
    if require_provenance:
        raise ValueError("Caching requires explicit backbone revision and weight provenance")
    return {"kind":"uncached_custom_provider","class":type(provider).__module__+"."+type(provider).__qualname__}

def task_fingerprint(context,provider,seed,protocol,metadata=None, require_provenance=False):
    assert_feature_permission(context,protocol)
    payload={"schema_version":SCHEMA_VERSION,"context":context_fingerprint(context),
             "provider":provider_fingerprint(provider,require_provenance),
             "seed":int(seed),"protocol":protocol,"metadata":metadata or {}}
    encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest(),json.loads(encoded)

class ProposalCache:
    def __init__(self, root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.hits=0;self.misses=0

    def get_or_compute(self, context:PermittedContext, provider, *, seed=0,
                       protocol="released_feature_frame_drop", metadata=None):
        key,payload=task_fingerprint(context,provider,seed,protocol,metadata,True)
        output=self.root/(key+".npz");manifest=self.root/(key+".json")
        # Serialize concurrent writers without caching any slow-encoder graph.
        with (self.root/(key+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if output.exists() or manifest.exists():
                if not (output.is_file() and manifest.is_file()):
                    raise RuntimeError("Incomplete proposal cache entry; remove only the broken entry and recompute")
                info=json.loads(manifest.read_text())
                if info.get("cache_key")!=key or info.get("fingerprint")!=payload:
                    raise RuntimeError("Cache fingerprint mismatch")
                if file_sha256(output)!=info.get("proposal_sha256"):
                    raise RuntimeError("Cached proposal integrity check failed")
                with np.load(output,allow_pickle=False) as values:
                    if set(values.files)!={"centered_mesh","root_step","root0"}:
                        raise RuntimeError("Unexpected cache arrays; learned outputs/labels cannot be cached")
                    proposal=MotionProposal(**{name:torch.from_numpy(values[name].copy()).to(context.uv.device)
                                               for name in values.files}).validate()
                self.hits+=1
            else:
                with torch.no_grad():
                    proposal=provider.reconstruct(context.detached(),seed=int(seed)).detached().validate()
                if proposal.centered_mesh.shape[:2]!=context.allowed.shape:
                    raise ValueError("Backbone proposal/context dimensions disagree")
                temporary=output.with_name(output.name+f".{os.getpid()}.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream,**{field.name:getattr(proposal,field.name).detach().cpu().numpy()
                                                for field in fields(proposal)})
                    stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,output)
                info={"cache_key":key,"fingerprint":payload,"proposal_sha256":file_sha256(output),
                      "cached_components":["frozen_backbone_proposal"],
                      "learned_encoder_outputs_cached":False,"contains_labels":False}
                temporary=manifest.with_name(manifest.name+f".{os.getpid()}.tmp")
                temporary.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
                os.replace(temporary,manifest)
                self.misses+=1
        return proposal.to(context.uv.device).detached(),key
