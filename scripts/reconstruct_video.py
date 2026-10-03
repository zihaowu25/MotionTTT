"""Reconstruct prepared observations or a video via a registered frozen extractor."""
import argparse,hashlib,importlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from motionttt.paths import ProjectPaths
from motionttt.runtime import select_device,resolve_path,sha256_file,load_config
from motionttt.workflow import (read_experiment,model_from_config,provider_from_config,
    build_from_observations,cache_from_config,loss_configs,extractor_from_config,configs_for_episode,source_sha256,configure_extractor_cache)
from motionttt.data.clip_dataset import ClipDataset
from motionttt.training.checkpoint import load_checkpoint
from motionttt.inference.adaptation import adapt_episode,AdaptationConfig,AdaptationResult,static_prediction
from motionttt.data.episodes import make_final_task,InsufficientObservations
from motionttt.contracts import MotionPrediction
from motionttt.tracking.experiment_log import sanitize_config
from motionttt.inference.output import save_prediction
from motionttt.inference.windowed import reconstruct_windowed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True);p.add_argument("--paths")
    source=p.add_mutually_exclusive_group(required=True);source.add_argument("--manifest");source.add_argument("--video")
    p.add_argument("--clip-id");p.add_argument("--extractor",help="module:factory(config) returning extract_video(path) and masked_extractor")
    p.add_argument("--extractor-config");p.add_argument("--checkpoint")
    p.add_argument("--output-dir",required=True);p.add_argument("--device",default="cuda")
    p.add_argument("--window-length",type=int);p.add_argument("--window-overlap",type=int,default=30)
    p.add_argument("--debug",action="store_true");control=p.add_mutually_exclusive_group()
    control.add_argument("--static",action="store_true");control.add_argument("--baseline",action="store_true");a=p.parse_args()
    if a.window_length is not None and not (a.window_length>=2 and 0<=a.window_overlap<a.window_length):
        raise ValueError("Require window-length>=2 and 0<=window-overlap<window-length")
    torch.set_num_threads(4)
    paths=ProjectPaths.load(a.paths);config=read_experiment(a.config,paths);device=select_device(a.device)
    started=time.perf_counter()
    checkpoint=None;model=None
    if not a.baseline:
        if not a.checkpoint:raise ValueError("An adapter checkpoint is required unless --baseline is selected")
        model=model_from_config(config,paths,device)
        checkpoint=resolve_path(a.checkpoint,paths)
        state=load_checkpoint(checkpoint,model)
        if state["provenance"].get("diagnostic_only") and not a.debug:
            raise ValueError("Debug checkpoint inference requires --debug")
        if state["config"].get("model",{})!=config.get("model",{}):raise ValueError("Checkpoint/model config mismatch")
    model_loading_seconds=time.perf_counter()-started
    extractor=extractor_from_config(config,paths) if a.manifest else None
    if a.manifest:
        if not a.clip_id:raise ValueError("--clip-id is required with --manifest")
        # This dataset instance never reads or verifies label files.
        dataset=ClipDataset(resolve_path(a.manifest,paths),load_labels=False,allow_diagnostic=a.debug)
        matches=[i for i,row in enumerate(dataset.rows) if row["clip_id"]==a.clip_id]
        if len(matches)!=1:raise ValueError("Clip identity must resolve uniquely")
        obs,unused,row=dataset[matches[0]]
    else:
        if not a.extractor or not a.extractor_config:raise ValueError("Raw video requires a frozen extractor and calibrated configuration")
        if config.get("episode",{}).get("protocol") not in ("rgb_occlusion","rgb_local_occlusion"):
            raise ValueError("Raw-video adaptation requires an explicit RGB episode protocol")
        module,name=a.extractor.split(":",1)
        factory=getattr(importlib.import_module(module),name)
        extraction=load_config(resolve_path(a.extractor_config,paths))
        frontend=factory(extraction)
        obs=frontend.extract_video(resolve_path(a.video,paths))
        extractor=configure_extractor_cache(getattr(frontend,"masked_extractor",None),paths)
        obs.validate()
    obs=obs.to(device);load_started=time.perf_counter()
    provider=provider_from_config(config,paths,device);cache=cache_from_config(paths)
    provider_loading_seconds=time.perf_counter()-load_started
    task_started=time.perf_counter()
    seed=int(config.get("seed",20261003))
    recovery,_=loss_configs(config)
    window_result=None
    if a.window_length is not None:
        window_started=time.perf_counter()
        window_result=reconstruct_windowed(
            obs,provider,model,episode_config=configs_for_episode(config,paths,obs),
            adaptation_config=AdaptationConfig(**config.get("adaptation",{})),
            recovery_config=recovery,cache=cache,seed=seed,
            window_length=a.window_length,window_overlap=a.window_overlap,
            mode="baseline" if a.baseline else "static" if a.static else "ttt",
            extractor=extractor)
        final=window_result.base_task;H=window_result.H;O=window_result.O;V=window_result.V
        # Selection is per window; -1 deliberately denotes no single global step.
        result=AdaptationResult(window_result.prediction,-1,
                 (not a.static and not a.baseline and all(item["fallback"] for item in window_result.window_trace)),
                 None,None,window_result.window_trace,time.perf_counter()-window_started,
                 "windowed_per_window_selection")
        task_seconds=None
    else:
        final=None;targets=None;H=None;O=None;V=None;ep=None
        if not (a.static or a.baseline):
            try:
                ep=build_from_observations(obs,None,provider,config,paths,cache,seed,extractor).to(device)
                final=ep.final_task;targets=ep.targets;H=ep.H;O=ep.O;V=ep.V
            except InsufficientObservations:
                ep=None
        if final is None:
            final,targets,H,O,V=make_final_task(obs,provider,configs_for_episode(config,paths,obs),
                                               cache=cache,seed=seed,extractor=extractor)
        task_seconds=time.perf_counter()-task_started
        if a.baseline:
            proposal=final.proposal;mesh=proposal.mesh_world();root=proposal.root_world()
            joints=None if obs.joint_regressor is None else torch.einsum("jn,tnc->tjc",obs.joint_regressor,mesh)
            result=AdaptationResult(MotionPrediction(proposal.centered_mesh,proposal.root_step,root,mesh,joints),
                           0,False,None,None,[],0.0,"frozen_backbone")
        elif a.static or ep is None:
            predict_started=time.perf_counter()
            pred=static_prediction(model,final)
            result=AdaptationResult(pred,0,ep is None and not a.static,None,None,[],
                     time.perf_counter()-predict_started,"static_requested" if a.static else "insufficient_independent_observations")
        else:
            result=adapt_episode(ep,model,AdaptationConfig(**config.get("adaptation",{})),recovery)
    target=resolve_path(a.output_dir,paths)
    metadata={"source_sha256":source_sha256(paths),
              "config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
              "config":sanitize_config(config),
              "input_sha256":sha256_file(resolve_path(a.manifest or a.video,paths)),
              "checkpoint_sha256":sha256_file(checkpoint) if checkpoint else None,"sampler_seed":seed,
              "proposal_cache_key":final.cache_key,"protocol":final.protocol,
              "diagnostic_only":a.debug,"gt_labels_read":False,"provider_fingerprint":provider.fingerprint(),
              "cache_hits":cache.hits,"cache_misses":cache.misses,
              "rgb_cache_hits":getattr(extractor,"cache_hits",None),
              "rgb_cache_misses":getattr(extractor,"cache_misses",None),
              "timings":{"adapter_loading_seconds":model_loading_seconds,"provider_loading_seconds":provider_loading_seconds,
                         "task_construction_seconds":task_seconds,
                         "adaptation_and_final_seconds":None if window_result else result.seconds,
                         "window_pipeline_seconds":result.seconds if window_result else None,
                         "total_seconds_before_export":time.perf_counter()-started},
              "mask_definition":"reliable deployment observations; not independently annotated physical occlusion GT"}
    if window_result is not None:metadata["windowed"]=window_result.metadata
    output=save_prediction(target,result.prediction,obs,metadata,result,
                           observed_mask=O,deployment_missing=H,reserved_check=V)
    print(json.dumps({"motion":str(output),"selected_step":result.selected_step,"fallback":result.fallback,
                      "initial_check":result.initial_score,"best_check":result.best_score,"seconds":result.seconds,
                      "provider_calls":getattr(provider,"calls",None),"cache_hits":cache.hits,"cache_misses":cache.misses}))

if __name__=="__main__":main()
