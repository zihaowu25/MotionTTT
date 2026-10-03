"""Bounded multi-GPU offline training with independent per-video fast states."""
import argparse, datetime, hashlib, json, os, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.distributed as dist
from motionttt.paths import ProjectPaths
from motionttt.runtime import sha256_file
from motionttt.workflow import read_experiment, model_from_config, loss_configs, provenance
from motionttt.data.resident_pilot import resident_bank
from motionttt.training.loops import TrainingConfig, warmup_objective, meta_objective
from motionttt.training.checkpoint import load_checkpoint, save_checkpoint, rng_state, restore_rng
from motionttt.tracking.experiment_log import ExperimentLogger

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial'); temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n'); temp.replace(path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['config', 'manifest', 'bank-index', 'output-dir']:
        p.add_argument('--'+name, required=True)
    p.add_argument('--stage', choices=['warmup','meta'], required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--resume'); p.add_argument('--initialize-from')
    p.add_argument('--run-scope',choices=['reviewed_internal_real_rgb_pilot','project_research_formal_v1'],default='reviewed_internal_real_rgb_pilot')
    p.add_argument('--shuffle-episodes',action='store_true')
    p.add_argument('--allow-root-policy-transfer',action='store_true',help='Initialize compatible weights with explicitly changed root policy')
    a = p.parse_args()
    if a.steps < 1 or (a.resume and a.initialize_from) or (a.allow_root_policy_transfer and not a.initialize_from): raise ValueError('Invalid run bounds')
    rank = int(os.environ.get('RANK',0)); world = int(os.environ.get('WORLD_SIZE',1))
    torch.set_num_threads(2); torch.cuda.set_device(0)
    if torch.cuda.device_count() != 1: raise ValueError('Expose exactly one reserved GPU per worker')
    device = torch.device('cuda:0')
    if world > 1: dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=5))
    paths = ProjectPaths.load(); config = read_experiment(a.config,paths)
    seed = int(config['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = model_from_config(config,paths,device); model.train()
    settings = dict(config['training']); lr = settings.pop('learning_rate'); accum = settings.pop('gradient_accumulation'); interval = settings.pop('checkpoint_every')
    inner = TrainingConfig(**settings); inner.validate()
    if accum < 1 or interval < 1: raise ValueError('Invalid schedule')
    recovery, supervision = loss_configs(config)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr)
    binding = provenance(config,a.manifest,paths,a.stage)
    binding.update({'episode_index_sha256':sha256_file(a.bank_index),'world_size':world,'global_episode_batch':world*accum,'scope':a.run_scope,'shuffle_episodes':a.shuffle_episodes,'labels_in_inner_loop':False})
    out = Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    start_step = 0
    if a.resume:
        preview = torch.load(a.resume,map_location='cpu',weights_only=True)
        if 'initialization' in preview.get('provenance',{}):
            binding['initialization']=preview['provenance']['initialization']
        state = load_checkpoint(a.resume,model,optimizer,binding)
        rank_rng = state['distributed_rng_states']
        if len(rank_rng) != world: raise ValueError('Resume world size changed')
        restore_rng(rank_rng[rank]); start_step = state['step']
    elif a.initialize_from:
        state = load_checkpoint(a.initialize_from,model)
        old_model = dict(state['config']['model']); new_model = dict(config['model'])
        if a.allow_root_policy_transfer:
            for field in ('root_policy','root_delta_bound'):
                old_model.pop(field,None); new_model.pop(field,None)
        binding['initialization']={'checkpoint_sha256':sha256_file(a.initialize_from),
            'root_policy_transfer':a.allow_root_policy_transfer,'previous_model':state['config']['model']}
        if old_model != new_model or state['provenance'].get('diagnostic_only'):
            raise ValueError('Initialization configuration or provenance differs')
    if start_step >= a.steps: raise ValueError('Target updates already reached')
    if world > 1:
        for param in model.parameters(): dist.broadcast(param.data,src=0)
    episodes = resident_bank(a.manifest,a.bank_index,'train',device,True)
    if len({row['clip_id'] for _,_,row,_ in episodes}) != len(episodes): raise ValueError('Unexpected duplicate training videos')
    logger = None; run_url = None
    if rank == 0:
        logger = ExperimentLogger(out/'tracking', {**config,'run_scope':binding}, run_id=(out.parent.name+'_'+out.name if a.run_scope=='project_research_formal_v1' else out.name), **config['tracking'])
        run_url = logger.run.url if logger.run is not None else None
        atomic_json(out/'run.json',{'wandb_url':run_url,'provenance':binding,'started_at':time.time()})
    if world > 1: dist.barrier()
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    try:
        permutations={}
        for update in range(start_step,a.steps):
            tick=time.perf_counter(); optimizer.zero_grad(set_to_none=True); records=[]
            for micro in range(accum):
                global_index=update*world*accum+rank*accum+micro
                epoch,index=divmod(global_index,len(episodes))
                if a.shuffle_episodes:
                    if epoch not in permutations:permutations={epoch:np.random.default_rng(seed+epoch).permutation(len(episodes))}
                    index=int(permutations[epoch][index])
                episode,_,_,_=episodes[index]
                if a.stage == 'warmup': loss, stats = warmup_objective(episode,model,supervision)
                else: loss, stats = meta_objective(episode,model,inner,recovery,supervision)
                if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite outer loss')
                (loss/accum).backward(); records.append({'loss':float(loss.detach()),**stats})
            params = list(model.parameters())
            # One collective for gradients; each episode has its own functional W.
            flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
            if not bool(torch.isfinite(flat).all()) or not bool(flat.abs().sum()>0): raise FloatingPointError('Invalid outer gradients')
            if world>1: dist.all_reduce(flat); flat.div_(world)
            offset=0
            for param in params:
                param.grad=flat[offset:offset+param.numel()].view_as(param).clone();offset+=param.numel()
            norm=torch.nn.utils.clip_grad_norm_(params,inner.grad_clip); optimizer.step()
            if not all(bool(torch.isfinite(p).all()) for p in params): raise FloatingPointError('Invalid parameter state')
            keys=sorted(records[0]); values=torch.tensor([sum(r[k] for r in records)/len(records) for k in keys],device=device)
            if world>1: dist.all_reduce(values);values.div_(world)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-tick
            if rank==0:
                metrics=dict(zip(keys,values.cpu().tolist()));metrics.update({'gradient_norm':float(norm),'update_seconds':elapsed,'episodes_per_second':world*accum/elapsed,'elapsed_seconds':time.perf_counter()-started,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3})
                logger.log(metrics,update+1); print(json.dumps({'step':update+1,**metrics}),flush=True)
            if (update+1)%interval==0 or update+1==a.steps:
                states=[None]*world if rank==0 else None
                if world>1:dist.gather_object(rng_state(),states,dst=0)
                else:states=[rng_state()]
                if rank==0:
                    target=out/'checkpoint.pt';save_checkpoint(target,model,optimizer,update+1,config,binding)
                    ck=torch.load(target,map_location='cpu',weights_only=True);ck['distributed_rng_states']=states;tmp=target.with_suffix('.partial');torch.save(ck,tmp);tmp.replace(target)
                    # Milestones keep warm-up and meta controls reviewable.
                    import shutil
                    shutil.copy2(target,out/f'step_{update+1:05d}.pt')
                if world>1:dist.barrier()
        summary={'completed_updates':a.steps,'stage':a.stage,'world_size':world,'global_episode_batch':world*accum,'clips':len(episodes),'training_seconds_this_invocation':time.perf_counter()-started,'checkpoint':str(out/'checkpoint.pt'),'wandb_url':run_url,'provenance':binding,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'formal_benchmark':False,'method_benefit_evaluated':False}
        atomic_json(out/f'rank_{rank}_summary.json',summary)
        if rank==0:atomic_json(out/'summary.json',summary)
    finally:
        if logger is not None:logger.close()
        if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
