"""Second-order, per-video GEM fast-weight meta learning."""
import json,time,os,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from .runtime import OUT,config,rows,load_episode,precision,write,sha,digest,verify_seal
from .offline import Geometry,Labels,outer_loss
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure


def recomputed_meta_gradient(a,episode,cfg,label,geometry):
    """Exact reverse differentiation of SGD; one Hessian graph at a time.

    For w'=w-eta*g(w,A), v <- v-eta*H_ww*v and
    dL/dA <- dL/dA-eta*H_Aw*v. No stop-gradient approximation.
    """
    distributed=dist.is_initialized()
    rank=dist.get_rank() if distributed else 0
    def average(value):
        value=value.detach().contiguous().clone()
        if distributed:dist.all_reduce(value);value/=dist.get_world_size()
        return value
    local=episode
    def support_objective(w):
        failure=None
        try:value,details=a.support_loss(local,w,cfg['loss_mode'])
        except AdaptationFailure as exc:failure=str(exc);value=details=None
        if distributed:
            ok=torch.tensor(int(failure is None),device='cuda')
            dist.all_reduce(ok,op=dist.ReduceOp.MIN)
            if not bool(ok):raise AdaptationFailure('At least one distributed support is invalid')
        elif failure:raise AdaptationFailure(failure)
        return value,details
    if distributed:
        if dist.get_world_size()!=2 or len(episode['supports'])!=2 or cfg.get('inner_clip') is not None:
            raise ValueError('Exact distributed meta requires two supports/two ranks and no inner clipping')
        local=dict(episode,supports=[episode['supports'][rank]])
        weight=a.initial_weight();states=[weight.detach().clone()];trace=[]
        for k in range(cfg['inner_steps']):
            support,details=support_objective(weight)
            gradient=average(torch.autograd.grad(support,weight)[0])
            loss_mean=average(support)
            if not torch.isfinite(gradient).all() or not torch.isfinite(loss_mean):
                raise AdaptationFailure('Nonfinite distributed support update')
            weight=(weight-cfg['inner_lr']*gradient).detach().requires_grad_(True)
            states.append(weight.detach().clone())
            trace.append(dict(step=k+1,support_loss=float(loss_mean),gradient_norm=float(gradient.norm()),
                weight_norm=float(weight.detach().norm()),support_details_local=details))
            del support,gradient
    else:
        weight,trace,states=adapt_episode(a,episode,cfg,meta=False,return_states=True)
    outer_ok=torch.ones((),device='cuda',dtype=torch.long)
    if rank==0:
        try:
            prediction=a.reconstruct(episode['final'],weight,full=True,differentiable=True)
            loss=outer_loss(prediction,label,geometry)
            if not torch.isfinite(loss):raise AdaptationFailure('Nonfinite outer loss')
            value=loss.detach()
            v,ga=torch.autograd.grad(loss,(weight,a.basis))
            accumulated=ga.detach().contiguous().clone();v=v.detach().contiguous()
            del prediction,loss,ga
        except AdaptationFailure:
            outer_ok.zero_()
    else:
        value=torch.zeros((),device='cuda');v=torch.zeros_like(weight);accumulated=torch.zeros_like(a.basis)
    if distributed:
        dist.broadcast(outer_ok,src=0)
    if not bool(outer_ok):raise AdaptationFailure('Invalid outer supervision/objective')
    if distributed:
        value=value.contiguous();v=v.contiguous();accumulated=accumulated.contiguous()
        for tensor in [value,v,accumulated]:dist.broadcast(tensor,src=0)
    del weight
    for state in reversed(states[:-1]):
        wi=state.detach().requires_grad_(True)
        support,_=support_objective(wi)
        g=torch.autograd.grad(support,wi,create_graph=True)[0]
        if cfg.get('inner_clip') is not None:
            g=g*(float(cfg['inner_clip'])/g.norm().clamp_min(1e-12)).clamp(max=1.)
        hw,ha=torch.autograd.grad((g*v).sum(),(wi,a.basis))
        accumulated=accumulated-cfg['inner_lr']*average(ha)
        v=v-cfg['inner_lr']*average(hw)
        del wi,support,g,hw,ha
    return value,trace,accumulated


def train(seed=11,updates=1024,debug=False,distributed_meta=False):
    if distributed_meta:
        from datetime import timedelta
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    primary=not dist.is_initialized() or dist.get_rank()==0
    precision();torch.manual_seed(seed)
    seal=None if debug else verify_seal()
    folder=OUT/('debug/training' if debug else 'training')/f'seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((OUT/'protocol/online.json').read_text())
    a=GEMAdapter(config());a.basis=torch.nn.Parameter(a.basis.detach().clone())
    from .training_precision import install,read_labels_fp32
    restore_precision=install(a,cfg.get('meta_precision','fp32'))
    optimizer=torch.optim.Adam([a.basis],lr=3e-4)
    geometry=Geometry();labels=Labels(geometry)
    eligible=[];unavailable=[]
    for row in rows('train'):
        p=OUT/'inputs'/row['job']['id']/'receipt.json'
        if p.exists() and json.loads(p.read_text())['status']=='ready':eligible.append(row)
        else:unavailable.append(row['job']['id'])
    if not eligible:raise ValueError('No usable training episodes')
    # Source-balanced, deterministic sampling. Every update starts W at zero.
    groups={}
    for row in eligible:groups.setdefault(row['job']['source_group'],[]).append(row)
    for g in groups:groups[g].sort(key=lambda r:digest([seed,r['job']['id']]))
    sources=sorted(groups,key=lambda s:digest([seed,s]));rng=np.random.default_rng(seed)
    cursor=effective=0;binding=dict(seal_sha256=sha(OUT/'protocol/seal.json') if seal else None,
        offline_labels_index_sha256=sha(OUT/'offline_labels.json'),
        online_sha256=sha(OUT/'protocol/online.json'),geometry=geometry.binding,seed=seed,updates=updates,
        support_world_size=dist.get_world_size() if dist.is_initialized() else 1)
    if seal and binding['offline_labels_index_sha256']!=seal['offline_labels_index_sha256']:
        raise ValueError('Training label index changed after the source seal')
    checkpoint=folder/'latest.pt'
    if checkpoint.exists():
        if sha(checkpoint)!=json.loads(checkpoint.with_suffix('.complete.json').read_text())['sha256']:
            raise ValueError('Checkpoint is not durably complete')
        state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        if state['binding']!=binding:raise ValueError('Resume identity differs')
        a.basis.data.copy_(state['basis']);optimizer.load_state_dict(state['optimizer'])
        cursor,effective=state['cursor'],state['effective_updates'];rng.bit_generator.state=state['numpy_rng']
        local_rank=dist.get_rank() if dist.is_initialized() else 0
        rng_state=state['rank_rng'][local_rank]
        torch.set_rng_state(rng_state['torch_rng'].cpu());torch.cuda.set_rng_state(rng_state['cuda_rng'].cpu())
    run=None
    if not debug and primary:
        import wandb
        run=wandb.init(entity='zihao-wu',project='MotionTTT',name=f'GEM-meta-seed{seed}',
            id=f'gem-ttt-v1-meta-{seed}',resume='allow',dir=str(folder),config=dict(**cfg,**binding,backbone=config()))
    start=time.monotonic()
    if primary:write(folder/'training_scope.json',dict(binding=binding,eligible=len(eligible),unavailable=unavailable,
        sources=len(sources),source_balanced=True,labels='training outer objective only',full_second_order=True))
    def save(final=False):
        local=dict(torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        if dist.is_initialized():
            rank_rng=[None]*dist.get_world_size();dist.all_gather_object(rank_rng,local)
        else:rank_rng=[local]
        if not primary:return
        target=folder/('final.pt' if final else 'latest.pt');tmp=target.with_suffix('.partial')
        basis=a.basis.detach().cpu()
        torch.save(dict(basis=basis,optimizer=optimizer.state_dict(),binding=binding,
            cursor=cursor,effective_updates=effective,numpy_rng=rng.bit_generator.state,
            rank_rng=rank_rng),tmp)
        os.replace(tmp,target)
        write(target.with_suffix('.complete.json'),dict(sha256=sha(target),effective_updates=effective,
            cursor=cursor,binding=binding,final=final,
            basis_sha256=hashlib.sha256(basis.contiguous().numpy().tobytes()).hexdigest()))
    while effective<updates:
        if cursor>max(updates*5,updates+len(eligible)):
            raise RuntimeError('Too many failed outer attempts; training not complete')
        source=sources[cursor%len(sources)]
        row=groups[source][int(rng.integers(len(groups[source])))];cursor+=1
        episode,receipt=load_episode(row);begin=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        try:
            label=read_labels_fp32(labels.load,row,episode,training=True)
            if not label['hidden'].any():raise AdaptationFailure('Training hidden 3D objective is undefined')
            loss,trace,gradient=recomputed_meta_gradient(a,episode,cfg,label,geometry)
            if not torch.isfinite(loss):raise AdaptationFailure('Nonfinite outer objective')
            a.basis.grad=gradient
            norm=torch.nn.utils.clip_grad_norm_([a.basis],1.)
            if not torch.isfinite(norm):raise AdaptationFailure('Nonfinite meta gradient')
            optimizer.step();effective+=1
            event=dict(update=effective,attempt=cursor,id=row['job']['id'],outer_pve_m=float(loss.detach()),
                meta_gradient_norm=float(norm),basis_norm=float(a.basis.detach().norm()),inner=trace,
                seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/1024**3)
            if run:run.log({k:v for k,v in event.items() if isinstance(v,(int,float))},step=effective)
        except AdaptationFailure as exc:
            event=dict(update=effective,attempt=cursor,id=row['job']['id'],failure=str(exc))
        if primary:
            with (folder/'events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
            write(folder/'status.json',dict(effective_updates=effective,target=updates,attempts=cursor,
                elapsed_seconds=time.monotonic()-start,last=event,complete=False))
        if effective and effective%4==0:save()
        del episode
    save(final=True);save()
    if primary:write(folder/'complete.json',dict(binding=binding,effective_updates=effective,attempts=cursor,
        final_sha256=sha(folder/'final.pt'),elapsed_seconds=time.monotonic()-start))
    if run:run.finish()
    restore_precision();a.close()
    if dist.is_initialized():dist.barrier();dist.destroy_process_group()
