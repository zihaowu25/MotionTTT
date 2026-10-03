"""Bounded offline warm-up/meta-training with source checks and resume state."""
import argparse,dataclasses,json,math,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from motionttt.paths import ProjectPaths
from motionttt.runtime import select_device,resolve_path
from motionttt.workflow import (read_experiment,model_from_config,provider_from_config,
    build_from_observations,build_warmup_episode,cache_from_config,provenance,enforce_training_rows,loss_configs,extractor_from_config)
from motionttt.data.clip_dataset import ClipDataset
from motionttt.training.loops import TrainingConfig,warmup_objective,meta_objective
from motionttt.training.checkpoint import save_checkpoint,load_checkpoint
from motionttt.tracking.experiment_log import ExperimentLogger


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True);p.add_argument("--paths")
    p.add_argument("--manifest",required=True);p.add_argument("--split",default="train")
    p.add_argument("--stage",choices=["warmup","meta"],required=True)
    p.add_argument("--steps",type=int,required=True);p.add_argument("--device",default="cuda",choices=["cpu","cuda","auto"])
    p.add_argument("--output-dir",required=True);p.add_argument("--resume");p.add_argument("--initialize-from")
    p.add_argument("--debug",action="store_true");a=p.parse_args()
    if a.steps<1:raise ValueError("--steps must be positive")
    if a.resume and a.initialize_from:raise ValueError("Choose resume or initialize-from")
    paths=ProjectPaths.load(a.paths);config=read_experiment(a.config,paths)
    device=select_device(a.device);torch.set_num_threads(4)
    seed=int(config.get("seed",20261003));random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    manifest=resolve_path(a.manifest,paths)
    dataset=ClipDataset(manifest,split=a.split,load_labels=True,allow_diagnostic=a.debug)
    enforce_training_rows(dataset,a.debug)
    if not len(dataset):raise ValueError("No training clips in selected split")
    model=model_from_config(config,paths,device);model.train()
    settings=dict(config.get("training",{}))
    lr=float(settings.pop("learning_rate",1e-4 if a.stage=="warmup" else 1e-5))
    accumulation=int(settings.pop("gradient_accumulation",4))
    checkpoint_every=int(settings.pop("checkpoint_every",100))
    if accumulation<1 or checkpoint_every<1 or not math.isfinite(lr) or lr<=0:raise ValueError("Invalid optimizer schedule")
    inner=TrainingConfig(**settings)
    recovery,supervision=loss_configs(config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
    provider=provider_from_config(config,paths,device)
    extractor=extractor_from_config(config,paths)
    binding=provenance(config,manifest,paths,a.stage,provider,a.debug)
    out=resolve_path(a.output_dir,paths);out.mkdir(parents=True,exist_ok=True)
    step=0
    if a.resume:
        state=load_checkpoint(resolve_path(a.resume,paths),model,optimizer,binding,restore_random_state=True);step=state["step"]
    elif a.initialize_from:
        state=load_checkpoint(resolve_path(a.initialize_from,paths),model)
        if state["provenance"].get("diagnostic_only") and not a.debug:
            raise ValueError("A debug checkpoint cannot initialize an unmarked formal run")
        if state["config"].get("model",{})!=config.get("model",{}):
            raise ValueError("Initialization model configuration differs")
    if step>=a.steps:raise ValueError("--steps denotes target total updates and is already reached")
    cache=cache_from_config(paths)
    tracking=dict(config.get("tracking",{}))
    logger=ExperimentLogger(out/"tracking",config,run_id=out.name,**tracking)
    started=time.perf_counter()
    try:
        for update in range(step,a.steps):
            optimizer.zero_grad(set_to_none=True);records=[]
            for micro in range(accumulation):
                sample_index=(update*accumulation+micro)%len(dataset)
                obs,labels,row=dataset[sample_index]
                obs=obs.to(device);labels=labels.to(device) if labels is not None else None
                episode_seed=seed+sample_index
                builder=build_warmup_episode if a.stage=="warmup" else build_from_observations
                episode=builder(obs,labels,provider,config,paths,cache,episode_seed,extractor).to(device)
                if a.stage=="warmup":loss,stats=warmup_objective(episode,model,supervision)
                else:loss,stats=meta_objective(episode,model,inner,recovery,supervision)
                if not bool(torch.isfinite(loss)):raise FloatingPointError("Nonfinite outer loss")
                (loss/accumulation).backward()
                records.append({"loss":float(loss.detach()),**stats})
            grads=[v.grad for v in model.parameters() if v.grad is not None]
            if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                raise FloatingPointError("Missing or nonfinite outer gradients")
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),inner.grad_clip)
            optimizer.step()
            if not all(bool(torch.isfinite(v).all()) for v in model.parameters()):
                raise FloatingPointError("Nonfinite slow model state")
            metrics={key:sum(item[key] for item in records)/len(records) for key in records[0]}
            metrics.update({"gradient_norm":float(norm),"elapsed_seconds":time.perf_counter()-started,
                            "diagnostic_only":a.debug})
            logger.log(metrics,update+1)
            print(json.dumps({"step":update+1,"loss":metrics["loss"],"gradient_norm":float(norm)}),flush=True)
            if (update+1)%checkpoint_every==0 or update+1==a.steps:
                save_checkpoint(out/"checkpoint.pt",model,optimizer,update+1,config,binding)
        result={"completed_updates":a.steps,"stage":a.stage,"diagnostic_only":a.debug,
                "device":str(device),"checkpoint":str(out/"checkpoint.pt"),
                "method_benefit_evaluated":False,"provenance":binding,
                "provider_calls":getattr(provider,"calls",None),"cache_hits":cache.hits,"cache_misses":cache.misses}
        (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    finally:logger.close()
if __name__=="__main__":main()
