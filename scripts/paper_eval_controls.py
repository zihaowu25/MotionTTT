"""Matched paper controls on the sealed formal GENMO episode prefixes.

This module does not modify historical code or training receipts. Each Meta task
uses two ranks for two supports of one episode. Static uses one GPU and learns a
shared W with A0 fixed. Training 3D labels are confined to the outer objective.
"""
import argparse
import collections
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import numpy as np
import torch
import torch.distributed as dist
import gem_meta_formal as formal
import gem_constraints_short as old
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import adapt_episode

OUT = ROOT / 'assets/runs/paper_evaluation_20261029_v1/controls'
SEEDS = [11, 29, 47]
VARIANTS = {'M00': (0., 'hidden'), 'M10': (1., 'hidden'), 'M01': (0., 'balanced'), 'Static': (1., 'balanced')}
TARGET = 128
read = lambda p: json.loads(Path(p).read_text())


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def path_for(variant, seed):
    return OUT / 'training' / f'genmo_{variant}_seed{seed}'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        bound()
        print('EXISTING_BOUND_PLAN', flush=True)
        return
    parent = formal.bound()
    snapshots = {}
    for seed in SEEDS:
        folder = formal.OUT / 'training' / f'seed{seed}'
        cp = folder / 'update00128.pt'
        receipt = read(cp.with_suffix('.complete.json'))
        st = torch.load(cp, map_location='cpu', weights_only=False)
        assert receipt['updates'] == TARGET and receipt['sha256'] == rt.sha(cp)
        assert st['updates'] == TARGET and st['cursor'] == TARGET
        assert st['binding'] == formal.binding(seed)
        ids = [json.loads(l)['id'] for l in (folder / 'events.jsonl').read_text().splitlines() if l.strip()][:TARGET]
        assert ids == parent['schedules'][str(seed)][:TARGET]
        snapshots[str(seed)] = dict(path=str(cp), sha256=receipt['sha256'], receipt_sha256=rt.sha(cp.with_suffix('.complete.json')),
                                   initial_basis_sha256=st['initial_basis_sha'], budget=TARGET, role='M11 same-prefix budget snapshot, not final1024')
    plan = dict(version='paper_evaluation_20261029_v1_controls_v2_logging', target=TARGET, seeds=SEEDS,
                variants={k:dict(visible_weight=v[0], outer=v[1], mode='static' if k=='Static' else 'meta') for k,v in VARIANTS.items()},
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_sha256=rt.sha(__file__), formal_plan_sha256=rt.sha(formal.OUT/'plan.json'),
                formal_source_hashes=parent['source_hashes'], formal_upstream_bindings=parent['upstream_bindings'],
                schedules={str(s):parent['schedules'][str(s)][:TARGET] for s in SEEDS},
                schedule_sha256={str(s):rt.digest(parent['schedules'][str(s)][:TARGET]) for s in SEEDS},
                online=parent['online'], optimizer=parent['optimizer'], backbone=parent['backbone'], M11=snapshots,
                selection='Final prescribed128; no test or development monitoring used for selection',
                static='A0 fixed, W shared offline, same128 ordered episodes and balanced 3D outer; no online updates',
                failures='Do not replace, skip or resample a failed prefix episode; stop that control and diagnose explicitly')
    rt.write(OUT/'plan.json',plan)
    rt.write(OUT/'status.json',dict(stage='prepared',complete=False))
    print(json.dumps(dict(stage='prepared',target=TARGET,M11=snapshots)),flush=True)


def bound():
    p = read(OUT/'plan.json')
    assert p['source_sha256'] == rt.sha(__file__), 'Control source mismatch; preserve checkpoint and migrate explicitly'
    parent = formal.bound()
    assert p['formal_plan_sha256'] == rt.sha(formal.OUT/'plan.json')
    assert p['formal_source_hashes'] == parent['source_hashes']
    for s in SEEDS:
        assert p['schedules'][str(s)] == parent['schedules'][str(s)][:TARGET]
        assert p['schedule_sha256'][str(s)] == rt.digest(p['schedules'][str(s)])
    return p


def binding(variant, seed):
    p = bound()
    return dict(plan_sha256=rt.sha(OUT/'plan.json'), source_sha256=p['source_sha256'], formal_plan_sha256=p['formal_plan_sha256'],
                backbone='genmo', variant=variant, seed=seed, target=TARGET, world_size=1 if variant=='Static' else 2,
                schedule_sha256=p['schedule_sha256'][str(seed)], variant_config=p['variants'][variant], online=dict(p['online'],visible_weight=VARIANTS[variant][0]))


def make_adapter(variant):
    a = formal.Adapter()
    a.visible_weight = VARIANTS[variant][0]
    return a


def init_dist():
    if 'LOCAL_RANK' in os.environ:
        from datetime import timedelta
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))
        assert dist.get_world_size() == 2
    else:
        torch.cuda.set_device(0)


def local_rng():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def save_state(path, a, weight, opt, bind, cursor, initial_sha, trace=None, final=False):
    rng = local_rng()
    states = [None] * dist.get_world_size() if dist.is_initialized() else [rng]
    if dist.is_initialized(): dist.all_gather_object(states, rng)
    if not dist.is_initialized() or dist.get_rank() == 0:
        obj = dict(binding=bind,basis=a.basis.detach().cpu(),static=weight.detach().cpu() if weight is not None else None,
                   optimizer=opt.state_dict(),cursor=cursor,updates=cursor,rng=states,initial_basis_sha=initial_sha,trace=trace,final=final)
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.partial'); torch.save(obj,tmp); os.replace(tmp,path)
        rt.write(path.with_suffix('.complete.json'),dict(complete=True,sha256=rt.sha(path),updates=cursor,cursor=cursor,final=final,binding=bind))
    if dist.is_initialized(): dist.barrier()


def restore(path, a, weight, opt, bind, rank):
    rec=read(path.with_suffix('.complete.json')); assert rec['sha256']==rt.sha(path)
    st=torch.load(path,map_location='cpu',weights_only=False)
    assert st['binding']==bind, 'Resume binding mismatch'
    assert st['cursor']==st['updates'] and torch.isfinite(st['basis']).all()
    a.basis.data.copy_(st['basis'].to('cuda'))
    if weight is not None:
        assert st['static'] is not None and torch.isfinite(st['static']).all()
        weight.data.copy_(st['static'].to('cuda'))
    else: assert st['static'] is None
    opt.load_state_dict(st['optimizer'])
    torch.set_rng_state(st['rng'][rank]['cpu']); torch.cuda.set_rng_state(st['rng'][rank]['cuda'])
    return st


def actual_episode(p,seed,cursor=0):
    ident=p['schedules'][str(seed)][cursor]
    row=next(r for r in rt.rows('train') if r['job']['id']==ident)
    ep,_=rt.load_episode(row)
    assert ep is not None and ep['contains_labels'] is False and len(ep['supports'])==2
    return row,ep


def reference(variant):
    from motionttt.experiments.gem.offline import Geometry, Labels
    p=bound();rt.precision();torch.set_num_threads(1)
    a=make_adapter(variant);a.basis=torch.nn.Parameter(a.basis.detach().clone())
    frozen=formal.frozen_state(a);g=Geometry();row,ep=actual_episode(p,11)
    lab=Labels(g).load(row,ep,training=True)
    with forbid_labels(),torch.no_grad():
        base=a.reconstruct(ep['final'],None,full=True)
        zero=a.reconstruct(ep['final'],a.initial_weight(),full=True)
        assert torch.equal(base['root_world'],zero['root_world']) and torch.equal(base['vertices_world'],zero['vertices_world'])
    value,trace,grad=old.meta_function(VARIANTS[variant][1])(a,ep,p['online'],lab,g)
    assert torch.isfinite(grad).all() and grad.norm()>0
    formal.frozen_check(a,frozen)
    q=OUT/'preflight'/f'{variant}_reference.pt';q.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(value=float(value),gradient=grad.cpu(),initial_basis_sha=tensor_sha(a.basis)),q)
    rt.write(q.with_suffix('.json'),dict(complete=True,variant=variant,reference_sha256=rt.sha(q),zero_exact=True,
             labels_forbidden_online=True,root_exact=True,frozen_unchanged=True,initial_basis_sha=tensor_sha(a.basis)))
    a.close();print('REFERENCE_COMPLETE',variant,flush=True)


def smoke(variant):
    from motionttt.experiments.gem.offline import Geometry,Labels
    init_dist();rank=dist.get_rank();p=bound();rt.precision();torch.set_num_threads(1)
    a=make_adapter(variant);a.basis=torch.nn.Parameter(a.basis.detach().clone());frozen=formal.frozen_state(a)
    opt=torch.optim.Adam([a.basis],lr=3e-4);g=Geometry();row,ep=actual_episode(p,11)
    lab=Labels(g).load(row,ep,training=True) if rank==0 else None
    initial=tensor_sha(a.basis);fn=old.meta_function(VARIANTS[variant][1]);begin=time.monotonic()
    value,trace,grad=fn(a,ep,p['online'],lab,g)
    ref=torch.load(OUT/'preflight'/f'{variant}_reference.pt',map_location='cpu',weights_only=False)
    relative=float((grad.cpu()-ref['gradient']).norm()/ref['gradient'].norm().clamp_min(1e-12))
    assert relative<2e-4,relative
    assert initial==ref['initial_basis_sha']
    a.basis.grad=grad;torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step()
    bind=dict(binding(variant,11),preflight=True)
    cp=OUT/'preflight'/f'{variant}_resume.pt';save_state(cp,a,None,opt,bind,1,initial)
    probe=(torch.rand(8),torch.rand(8,device='cuda'))
    value,trace,grad=fn(a,ep,p['online'],lab,g);a.basis.grad=grad;torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step()
    expected=a.basis.detach().clone();expected_opt=copy.deepcopy(opt.state_dict())
    restore(cp,a,None,opt,bind,rank)
    actual_probe=(torch.rand(8),torch.rand(8,device='cuda'))
    assert all(torch.equal(x,y) for x,y in zip(probe,actual_probe))
    value,trace,grad=fn(a,ep,p['online'],lab,g);a.basis.grad=grad;torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step()
    difference=float((a.basis-expected).abs().max());assert torch.allclose(a.basis,expected,atol=2e-7,rtol=2e-6),difference
    for key,st in expected_opt['state'].items():
        for n,x in st.items():
            y=opt.state_dict()['state'][key][n]
            if torch.is_tensor(x): assert torch.allclose(x,y,atol=2e-7,rtol=2e-6)
    formal.frozen_check(a,frozen)
    if rank==0:
        rt.write(OUT/'preflight'/f'{variant}_smoke.json',dict(complete=True,variant=variant,gradient_relative_l2=relative,
                 resume_max_abs=difference,rank_rng_exact=True,frozen_unchanged=True,initial_basis_sha=initial,seconds=time.monotonic()-begin))
    a.close();dist.barrier();dist.destroy_process_group()


def static_smoke():
    from motionttt.experiments.gem.offline import Geometry,Labels
    p=bound();rt.precision();torch.set_num_threads(1);torch.cuda.set_device(0)
    a=make_adapter('Static');a.basis=a.basis.detach();initial=tensor_sha(a.basis)
    weight=torch.nn.Parameter(a.initial_weight().detach());opt=torch.optim.Adam([weight],lr=3e-4)
    frozen=formal.frozen_state(a);g=Geometry();row,ep=actual_episode(p,11);lab=Labels(g).load(row,ep,training=True)
    with forbid_labels(),torch.no_grad():
        base=a.reconstruct(ep['final'],None,full=True);zero=a.reconstruct(ep['final'],weight,full=True)
        assert torch.equal(base['vertices_world'],zero['vertices_world']) and torch.equal(base['root_world'],zero['root_world'])
        root=base['root_world'].detach().clone()
    def step():
        opt.zero_grad(set_to_none=True)
        pred=a.reconstruct(ep['final'],weight,full=True,differentiable=True)
        assert torch.equal(pred['root_world'],root)
        h,c,_=old.region_errors(pred,lab,g);loss=.5*(h+c)
        grad=torch.autograd.grad(loss,weight)[0];assert torch.isfinite(grad).all() and grad.norm()>0
        weight.grad=grad;torch.nn.utils.clip_grad_norm_([weight],1.);opt.step()
        return float(loss.detach())
    begin=time.monotonic();step();bind=dict(binding('Static',11),preflight=True)
    cp=OUT/'preflight'/'Static_resume.pt';save_state(cp,a,weight,opt,bind,1,initial)
    probe=(torch.rand(8),torch.rand(8,device='cuda'));step();expected=weight.detach().clone();expected_opt=copy.deepcopy(opt.state_dict())
    restore(cp,a,weight,opt,bind,0);actual=(torch.rand(8),torch.rand(8,device='cuda'));assert all(torch.equal(x,y) for x,y in zip(probe,actual))
    step();difference=float((weight-expected).abs().max());assert torch.allclose(weight,expected,atol=2e-7,rtol=2e-6),difference
    for key,st in expected_opt['state'].items():
        for n,x in st.items():
            if torch.is_tensor(x):assert torch.allclose(x,opt.state_dict()['state'][key][n],atol=2e-7,rtol=2e-6)
    assert tensor_sha(a.basis)==initial;formal.frozen_check(a,frozen)
    rt.write(OUT/'preflight'/'Static_smoke.json',dict(complete=True,zero_exact=True,root_exact=True,basis_frozen=True,
             optimizer_resume=True,rng_resume=True,resume_max_abs=difference,seconds=time.monotonic()-begin))
    a.close()


def wandb_logger(folder,variant,seed,bind):
    import wandb
    ident=f'paper-eval-20261029-v1-{variant}-s{seed}'
    mode=os.environ.get('WANDB_MODE','online')
    try:
        run=wandb.init(entity='zihao-wu',project='MotionTTT',name=f'GENMO-{variant}-B128-seed{seed}',id=ident,
                       dir=str(folder),mode=mode,resume='allow' if mode=='online' else None,
                       settings=wandb.Settings(init_timeout=20),config=bind)
        mode='offline' if getattr(run,'offline',False) else 'online'
    except Exception as exc:
        rt.write(folder/'wandb_online_failure.json',dict(error_type=type(exc).__name__))
        try:wandb.teardown()
        except Exception:pass
        try:
            run=wandb.init(entity='zihao-wu',project='MotionTTT',name=f'GENMO-{variant}-B128-seed{seed}',id=ident,
                           dir=str(folder),mode='offline',settings=wandb.Settings(init_timeout=20),config=bind)
            mode='offline'
        except Exception as second:
            rt.write(folder/'wandb_receipt.json',dict(mode='local_events_only',id=ident,error_type=type(second).__name__,training_not_blocked=True))
            return None
    rt.write(folder/'wandb_receipt.json',dict(mode=mode,id=ident))
    return run


def finish_logger(run,folder):
    if run is not None:
        try:run.finish()
        except Exception as exc:rt.write(folder/'wandb_finish_failure.json',dict(error_type=type(exc).__name__,training_checkpoint_preserved=True))


def train(variant,seed):
    from motionttt.experiments.gem.offline import Geometry,Labels
    static=variant=='Static';init_dist();distributed=dist.is_initialized();rank=dist.get_rank() if distributed else 0
    assert distributed != static
    p=bound();rt.precision();torch.set_num_threads(1)
    if not static: assert read(OUT/'preflight'/f'{variant}_smoke.json')['complete']
    else: assert read(OUT/'preflight'/'Static_smoke.json')['complete']
    a=make_adapter(variant);initial=tensor_sha(a.basis)
    assert initial==p['M11'][str(seed)]['initial_basis_sha256']
    if static:
        a.basis=a.basis.detach();parameter=torch.nn.Parameter(a.initial_weight().detach());weight=parameter
    else:
        a.basis=torch.nn.Parameter(a.basis.detach().clone());parameter=a.basis;weight=None
    opt=torch.optim.Adam([parameter],lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    frozen=formal.frozen_state(a);g=Geometry();labels=Labels(g);bind=binding(variant,seed);torch.manual_seed(seed)
    folder=path_for(variant,seed);folder.mkdir(parents=True,exist_ok=True);latest=folder/'latest.pt';cursor=0
    if latest.exists():
        st=restore(latest,a,weight,opt,bind,rank);cursor=st['cursor'];assert st['initial_basis_sha']==initial
        if rank==0:
            events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines() if l.strip()]
            orphan=[e for e in events if e['updates']>cursor]
            if orphan:rt.write(folder/f'orphan_events_{time.time_ns()}.json',orphan)
            (folder/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events if e['updates']<=cursor))
    run=wandb_logger(folder,variant,seed,bind) if rank==0 else None
    stop=[False]
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *args:stop.__setitem__(0,True))
    lookup={r['job']['id']:r for r in rt.rows('train')};start=time.monotonic();fn=old.meta_function(VARIANTS[variant][1])
    try:
        while cursor<TARGET:
            flag=torch.tensor(int(stop[0]),device='cuda')
            if distributed:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            if bool(flag):break
            ident=p['schedules'][str(seed)][cursor];ep,_=rt.load_episode(lookup[ident]);assert ep is not None
            lab=labels.load(lookup[ident],ep,training=True) if rank==0 else None
            begin=time.monotonic();opt.zero_grad(set_to_none=True)
            if static:
                pred=a.reconstruct(ep['final'],weight,full=True,differentiable=True)
                hidden,clear,_=old.region_errors(pred,lab,g);value=.5*(hidden+clear)
                grad=torch.autograd.grad(value,parameter)[0];inner=[];del pred
            else:value,inner,grad=fn(a,ep,p['online'],lab,g)
            assert torch.isfinite(value) and torch.isfinite(grad).all(),'Nonfinite control; strict matched prefix cannot skip this episode'
            parameter.grad=grad;norm=torch.nn.utils.clip_grad_norm_([parameter],1.);assert torch.isfinite(norm)
            opt.step();cursor+=1;assert torch.isfinite(parameter).all();formal.frozen_check(a,frozen)
            if static:assert tensor_sha(a.basis)==initial
            event=dict(updates=cursor,cursor=cursor,id=ident,loss_m=float(value),gradient_norm=float(norm),
                       parameter_norm=float(parameter.norm()),seconds=time.monotonic()-begin,
                       inner=inner,peak_gib=torch.cuda.max_memory_allocated()/1024**3)
            if rank==0:
                with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                rt.write(folder/'status.json',dict(**event,target=TARGET,complete=False));print(json.dumps(event),flush=True)
                if run:run.log({k:v for k,v in event.items() if isinstance(v,(int,float))},step=cursor)
            if cursor%4==0:save_state(latest,a,weight,opt,bind,cursor,initial,inner)
            if cursor in [64,128]:save_state(folder/f'update{cursor:05d}.pt',a,weight,opt,bind,cursor,initial,inner)
            del ep,lab,grad
        complete=cursor==TARGET;save_state(latest,a,weight,opt,bind,cursor,initial)
        if complete:save_state(folder/'final.pt',a,weight,opt,bind,cursor,initial,final=True)
        if rank==0:
            rec=dict(complete=complete,updates=cursor,cursor=cursor,binding=bind,seconds=time.monotonic()-start,
                     final_sha256=rt.sha(folder/'final.pt') if complete else None,initial_basis_sha256=initial)
            rt.write(folder/('complete.json' if complete else 'partial.json'),rec);rt.write(folder/'status.json',rec)
        finish_logger(run,folder)
        a.close()
        if distributed:dist.barrier();dist.destroy_process_group()
        if not complete:raise RuntimeError('Control interrupted before128 effective updates')
    except BaseException as exc:
        if rank==0:rt.write(folder/'error.json',dict(error_type=type(exc).__name__,message=str(exc),updates=cursor,latest_exists=latest.exists()))
        raise


def verify():
    p=bound();records=[]
    for variant in VARIANTS:
        for seed in SEEDS:
            folder=path_for(variant,seed);cp=folder/'final.pt';rec=read(cp.with_suffix('.complete.json'))
            st=torch.load(cp,map_location='cpu',weights_only=False)
            assert rec['sha256']==rt.sha(cp) and rec['final'] and st['final']
            assert st['binding']==binding(variant,seed) and st['updates']==TARGET and st['cursor']==TARGET
            assert st['basis'].shape==(1024,96) and torch.isfinite(st['basis']).all()
            param=st['static'] if variant=='Static' else st['basis']
            assert torch.isfinite(param).all() and param.shape==(1024,96)
            events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines() if l.strip()]
            assert len(events)==TARGET and [e['id'] for e in events]==p['schedules'][str(seed)]
            assert [e['updates'] for e in events]==list(range(1,TARGET+1))
            for o in st['optimizer']['state'].values():
                assert float(o['step'])==TARGET and torch.isfinite(o['exp_avg']).all() and torch.isfinite(o['exp_avg_sq']).all()
            assert len(st['rng'])==(1 if variant=='Static' else 2)
            records.append(dict(variant=variant,seed=seed,path=str(cp),sha256=rec['sha256'],updates=TARGET,static=variant=='Static'))
    rt.write(OUT/'training_acceptance.json',dict(complete=True,records=records,M11=p['M11'],plan_sha256=rt.sha(OUT/'plan.json')))
    return records


def command(action,variant,seed=None,distributed=False):
    args=[sys.executable]
    if distributed:args+=['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2']
    args += [str(Path(__file__).resolve()),action,'--variant',variant]
    if seed is not None:args+=['--seed',str(seed)]
    return args


def execute():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'executor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();(OUT/'executor').mkdir(exist_ok=True)
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    gpu={int(l.split(',')[0]):l.split(',')[1].strip() for l in query.splitlines()}
    assert all(i in gpu for i in range(6))
    def phase(tasks,name):
        queue=list(tasks);active={};done=[];failures=[]
        while queue or active:
            used={i for r in active.values() for i in r['slots']};free=[i for i in range(6) if i not in used]
            for task in list(queue):
                ident,argv,n,check=task
                if check():queue.remove(task);done.append(dict(id=ident,reused=True,exit_code=0));continue
                if len(free)<n:continue
                slots=free[:n];free=free[n:];queue.remove(task)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(gpu[i] for i in slots),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                logpath=OUT/'executor'/(ident+'.log');handle=logpath.open('a')
                proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                active[ident]=dict(proc=proc,handle=handle,slots=slots,log=str(logpath),started=time.time(),check=check)
                rt.write(OUT/'executor'/(ident+'.json'),dict(pid=proc.pid,slots=slots,command=argv,started=time.time(),complete=False))
            for ident,r in list(active.items()):
                rc=r['proc'].poll()
                if rc is None:continue
                r['handle'].close();ok=rc==0 and r['check']()
                rec=dict(id=ident,exit_code=rc,complete=ok,slots=r['slots'],started=r['started'],ended=time.time(),log=r['log'])
                rt.write(OUT/'executor'/(ident+'.json'),rec);done.append(rec)
                if not ok:failures.append(rec)
                del active[ident]
            rt.write(OUT/'status.json',dict(stage=name,complete=False,queued=len(queue),active={k:dict(pid=r['proc'].pid,slots=r['slots'],started=r['started']) for k,r in active.items()},done=len(done),failures=failures))
            if queue or active:time.sleep(20)
        if failures:raise RuntimeError('Control phase failures: '+str([(r['id'],r['exit_code']) for r in failures]))
    references=[(f'reference_{v}',command('reference',v),1,lambda v=v:(OUT/'preflight'/f'{v}_reference.json').exists()) for v in ['M00','M10','M01']]
    # Reference outputs use .json beside their .pt file.
    phase(references,'reference_smoke')
    smokes=[(f'smoke_{v}',command('smoke',v,distributed=True),2,lambda v=v:(OUT/'preflight'/f'{v}_smoke.json').exists() and read(OUT/'preflight'/f'{v}_smoke.json')['complete']) for v in ['M00','M10','M01']]
    phase(smokes,'distributed_resume_smoke')
    phase([('smoke_Static',command('static-smoke','Static'),1,lambda:(OUT/'preflight'/'Static_smoke.json').exists() and read(OUT/'preflight'/'Static_smoke.json')['complete'])],'static_resume_smoke')
    tasks=[]
    for seed in SEEDS:
        for v in ['M00','M10','M01']:
            tasks.append((f'train_{v}_{seed}',command('train',v,seed,True),2,lambda v=v,s=seed:(path_for(v,s)/'complete.json').exists() and read(path_for(v,s)/'complete.json')['complete']))
    for seed in SEEDS:
        tasks.append((f'train_Static_{seed}',command('train','Static',seed),1,lambda s=seed:(path_for('Static',s)/'complete.json').exists() and read(path_for('Static',s)/'complete.json')['complete']))
    phase(tasks,'training')
    records=verify();rt.write(OUT/'status.json',dict(stage='complete',complete=True,controls=len(records),M11_reused=3))
    print('CONTROLS_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','reference','smoke','static-smoke','train','verify','execute'])
    p.add_argument('--variant',choices=list(VARIANTS),default='M00');p.add_argument('--seed',type=int,choices=SEEDS,default=11)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='reference':reference(a.variant)
    elif a.action=='smoke':smoke(a.variant)
    elif a.action=='static-smoke':static_smoke()
    elif a.action=='train':train(a.variant,a.seed)
    elif a.action=='verify':verify()
    else:execute()


if __name__=='__main__':main()
