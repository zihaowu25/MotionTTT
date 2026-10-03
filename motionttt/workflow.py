"""Shared construction for training, caching, and label-free reconstruction."""
import dataclasses,hashlib,importlib,json
from pathlib import Path
import torch
from motionttt.runtime import load_config,resolve_path,sha256_file
from motionttt.models.motion_refiner import MotionRefiner,AdapterConfig
from motionttt.losses.observation_recovery import RecoveryLossConfig
from motionttt.losses.motion_supervision import SupervisionConfig
from motionttt.data.episodes import EpisodeConfig,build_episode,make_final_task
from motionttt.contracts import Episode
from motionttt.backbones.proposal_cache import ProposalCache
from motionttt.backbones.external_mesh_provider import SyntheticMathProvider,ExternalMeshProvider


def read_experiment(path,paths):
    config=load_config(path)
    allowed={"schema_version","model","episode","provider","recovery_loss","supervision",
             "training","adaptation","tracking","data","seed","parts_path","extractor"}
    unknown=set(config)-allowed
    if unknown:raise ValueError("Unknown experiment keys: "+str(sorted(unknown)))
    if config.get("schema_version",1)!=1:raise ValueError("Unsupported experiment schema")
    return config


def parts_from_config(config,paths,num_vertices):
    if not config.get("parts_path"):return None
    source=resolve_path(config["parts_path"],paths)
    data=load_config(source)
    part=data["vertex_to_part"] if isinstance(data,dict) else data
    tensor=torch.tensor(part,dtype=torch.long)
    if tensor.shape!=(num_vertices,) or bool((tensor<0).any()):
        raise ValueError("part mapping must assign each declared vertex")
    return tensor


def model_from_config(config,paths,device):
    settings=AdapterConfig(**config.get("model",{}))
    parts=parts_from_config(config,paths,settings.num_vertices)
    return MotionRefiner(settings,vertex_to_part=parts).to(device)


def provider_from_config(config,paths,device):
    settings=dict(config.get("provider",{}))
    kind=settings.pop("kind",None)
    if kind=="synthetic_math":return SyntheticMathProvider(**settings)
    if kind=="external_mesh":
        if device.type!="cuda":raise ValueError("External released reconstruction requires CUDA")
        upstream=resolve_path(settings.pop("upstream_root","{project_root}/../open-source/DuoMo"),paths)
        checkpoints=resolve_path(settings.pop("checkpoint_root","{assets_root}/checkpoints/external/reconstruction"),paths)
        return ExternalMeshProvider(upstream,checkpoints,**settings)
    raise ValueError("Set provider.kind to synthetic_math or external_mesh")


def configs_for_episode(config,paths,obs):
    settings=dict(config.get("episode",{}))
    parts=parts_from_config(config,paths,obs.uv.shape[1])
    if parts is not None:settings["body_parts"]=parts.to(obs.uv.device)
    return EpisodeConfig(**settings)


def configure_extractor_cache(extractor,paths,enabled=True):
    if extractor is not None and enabled:
        extractor.set_cache_root(paths.asset("cache/observations/masked_rgb"))
    return extractor


def extractor_from_config(config,paths):
    settings=config.get("extractor")
    if not settings:return None
    from motionttt.observations.extraction import MaskedRGBExtractor,FixedImageRectangle
    options=dict(settings)
    cache_enabled=bool(options.pop("cache_enabled",True))
    if "factory" in options:
        spec=options.pop("factory")
        source=options.pop("config")
        if options:raise ValueError("Unexpected frontend factory settings: "+str(sorted(options)))
        module,name=spec.split(":",1)
        frontend=getattr(importlib.import_module(module),name)(load_config(resolve_path(source,paths)))
        extractor=getattr(frontend,"masked_extractor",None)
        if not isinstance(extractor,MaskedRGBExtractor):
            raise TypeError("Frontend factory must expose a MaskedRGBExtractor")
    else:
        resources={k:str(resolve_path(v,paths)) for k,v in options.pop("resources",{}).items()}
        rectangles=[FixedImageRectangle(**v) for v in options.pop("rectangles",[])]
        plugin=options.pop("plugin")
        extractor=MaskedRGBExtractor.from_plugin(plugin,resources=resources,rectangles=rectangles,**options)
    return configure_extractor_cache(extractor,paths,cache_enabled)


def build_from_observations(obs,labels,provider,config,paths,cache,seed,extractor=None):
    return build_episode(obs,provider,configs_for_episode(config,paths,obs),
                         labels=labels,cache=cache,seed=seed,extractor=extractor)


def build_warmup_episode(obs,labels,provider,config,paths,cache,seed,extractor=None):
    # Static supervision consumes only the deployed final proposal, no recovery bank.
    task,targets,H,O,unused_V=make_final_task(obs,provider,configs_for_episode(config,paths,obs),
                                             cache=cache,seed=seed,extractor=extractor)
    return Episode([],task,task,targets,H,O,torch.zeros_like(O),labels).validate()


def cache_from_config(paths):
    return ProposalCache(paths.asset("cache/proposals/episodes"))


def source_sha256(paths):
    digest=hashlib.sha256()
    for p in sorted(list((paths.project_root/"motionttt").rglob("*.py"))+list((paths.project_root/"scripts").glob("*.py"))):
        digest.update(str(p.relative_to(paths.project_root)).encode());digest.update(p.read_bytes())
    return digest.hexdigest()


def provenance(config,manifest,paths,stage,provider=None,diagnostic_only=False):
    return {"manifest_sha256":sha256_file(manifest),
            "config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            "source_sha256":source_sha256(paths),"stage":stage,
            "diagnostic_only":bool(diagnostic_only),
            "parts_sha256":sha256_file(resolve_path(config["parts_path"],paths)) if config.get("parts_path") else None,
            "provider":json.loads(json.dumps(provider.fingerprint())) if provider is not None else None}


def enforce_training_rows(dataset,debug):
    for row in dataset.rows:
        if row.get("training_ready") and not row.get("diagnostic_only"):continue
        if debug and row.get("dataset")=="synthetic_debug":continue
        if debug and row.get("protocol")=="synthetic_math":continue
        raise ValueError("Training data not approved: "+str(row.get("clip_id")))


def loss_configs(config):
    return RecoveryLossConfig(**config.get("recovery_loss",{})),SupervisionConfig(**config.get("supervision",{}))
