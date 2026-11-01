"""Versioned, matched GENMO 1024-update controls with explicit 128-state migration.

Uses the original mathematical implementation, not a rewritten Meta gradient.
The original 128-update runner, formal models and their bindings stay immutable.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import torch.distributed as dist
import paper_eval_controls as original
import gem_meta_formal as formal
import gem_constraints_short as math
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels

OUT=ROOT/'assets/runs/paper_evaluation_genmo1024_20261101_v1'
ORIGIN=ROOT/'assets/runs/paper_evaluation_20261029_v1/controls'
SEEDS=(11,29,47);VARIANTS=original.VARIANTS;TARGET=1024
read=lambda p:json.loads(Path(p).read_text())
sha=rt.sha

def folder(variant,seed):return OUT/'training'/f'{variant}_seed{seed}'

def origin_binding(variant,seed,p=None):
    p=p or read(ORIGIN/'plan.json')
    return dict(plan_sha256=sha(ORIGIN/'plan.json'),source_sha256=p['source_sha256'],formal_plan_sha256=p['formal_plan_sha256'],
        backbone='genmo',variant=variant,seed=seed,target=128,world_size=1 if variant=='Static' else 2,
        schedule_sha256=p['schedule_sha256'][str(seed)],variant_config=p['variants'][variant],
        online=dict(p['online'],visible_weight=VARIANTS[variant][0]))

def bound():
    p=read(OUT/'plan.json')
    assert p['source_sha256']==sha(__file__),'New control source changed; explicit new version required'
    assert p['original_source_sha256']==sha(original.__file__)
    assert p['formal_plan_sha256']==sha(formal.OUT/'plan.json')
    formal.bound()
    return p

def binding(variant,seed):
    p=bound()
    return dict(plan_sha256=sha(OUT/'plan.json'),source_sha256=p['source_sha256'],original_source_sha256=p['original_source_sha256'],
        formal_plan_sha256=p['formal_plan_sha256'],backbone='genmo',variant=variant,seed=seed,target=TARGET,
        world_size=1 if variant=='Static' else 2,schedule_sha256=p['schedule_sha256'][str(seed)],
        variant_config=p['variants'][variant],online=dict(p['online'],visible_weight=VARIANTS[variant][0]))

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():bound();print('EXISTING_BOUND_PLAN',flush=True);return
    parent=formal.bound();previous=read(ORIGIN/'plan.json')
    assert previous['source_sha256']==sha(original.__file__)
    assert previous['optimizer']==parent['optimizer'] and previous['online']==parent['online']
    schedules={};m11={};origins={}
    for seed in SEEDS:
        f=formal.OUT/'training'/f'seed{seed}';events=[json.loads(l) for l in (f/'events.jsonl').read_text().splitlines() if l.strip()]
        accepted=[e for e in events if not e.get('skipped')]
        assert len(accepted)==1024 and [e['updates'] for e in accepted]==list(range(1,1025))
        ids=[e['id'] for e in accepted];assert ids[:128]==previous['schedules'][str(seed)]
        assert ids==parent['schedules'][str(seed)][:1024]
        schedules[str(seed)]=ids
        path=f/'final.pt';rec=read(path.with_suffix('.complete.json'));st=torch.load(path,map_location='cpu',weights_only=False)
        assert sha(path)==rec['sha256'] and st['binding']==formal.binding(seed)
        assert st['final'] and st['updates']==st['cursor']==1024 and torch.isfinite(st['basis']).all()
        m11[str(seed)]=dict(path=str(path),sha256=sha(path),initial_basis_sha256=st['initial_basis_sha'],event_sha256=sha(f/'events.jsonl'))
        for variant in VARIANTS:
            f=ORIGIN/'training'/f'genmo_{variant}_seed{seed}';path=f/'final.pt'
            rec=read(path.with_suffix('.complete.json'));state=torch.load(path,map_location='cpu',weights_only=False)
            assert rec['sha256']==sha(path) and state['binding']==origin_binding(variant,seed,previous)
            assert state['final'] and state['cursor']==state['updates']==128
            assert state['initial_basis_sha']==st['initial_basis_sha']
            assert tuple(state['basis'].shape)==(1024,96) and torch.isfinite(state['basis']).all()
            assert len(state['rng'])==(1 if variant=='Static' else 2)
            assert len(state['optimizer']['state'])==1
            for item in state['optimizer']['state'].values():
                assert int(item['step'])==128 and torch.isfinite(item['exp_avg']).all() and torch.isfinite(item['exp_avg_sq']).all()
            ev=[json.loads(l) for l in (f/'events.jsonl').read_text().splitlines() if l.strip()]
            assert [e['id'] for e in ev]==ids[:128] and [e['updates'] for e in ev]==list(range(1,129))
            origins[f'{variant}_{seed}']=dict(path=str(path),sha256=sha(path),receipt_sha256=sha(path.with_suffix('.complete.json')),
                events_path=str(f/'events.jsonl'),events_sha256=sha(f/'events.jsonl'),binding=state['binding'])
    plan=dict(version='paper_evaluation_genmo1024_20261101_v1_r2',created=time.time(),target=TARGET,seeds=list(SEEDS),
        source_sha256=sha(__file__),original_source_sha256=sha(original.__file__),formal_plan_sha256=sha(formal.OUT/'plan.json'),
        source_commit=subprocess.check_output(['git','-c',f'safe.directory={ROOT}','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        optimizer=parent['optimizer'],online=parent['online'],backbone=parent['backbone'],
        variants=previous['variants'],schedules=schedules,schedule_sha256={s:rt.digest(v) for s,v in schedules.items()},
        M11=m11,origins=origins,origin_plan_sha256=sha(ORIGIN/'plan.json'),
        selection='Final prescribed1024, no result-dependent checkpoint, seed, episode or hyperparameter selection',
        failures='Stop affected job; do not replace or skip any scheduled episode',
        execution='Two local ranks per Meta task, one rank per Static task; 128-update scheduling quanta')
    rt.write(OUT/'plan.json',plan)
    rt.write(OUT/'status.json',dict(stage='prepared',complete=False))
    print('PREPARED_12_CONTROLS_3_FORMAL_REUSED',flush=True)

def migrate():
    p=bound()
    for variant in VARIANTS:
        for seed in SEEDS:
            f=folder(variant,seed);f.mkdir(parents=True,exist_ok=True)
            target=f/'migrated00128.pt';origin=p['origins'][f'{variant}_{seed}']
            if target.exists():
                r=read(target.with_suffix('.complete.json'));assert r['sha256']==sha(target)
                continue
            assert sha(origin['path'])==origin['sha256'] and sha(origin['events_path'])==origin['events_sha256']
            state=torch.load(origin['path'],map_location='cpu',weights_only=False)
            assert state['binding']==origin['binding']
            state=copy.deepcopy(state);state['binding']=binding(variant,seed);state['final']=False
            state['migration_origin']=origin
            temp=target.with_suffix('.partial');torch.save(state,temp);os.replace(temp,target)
            rec=dict(complete=True,sha256=sha(target),updates=128,cursor=128,final=False,binding=state['binding'],migration_origin=origin)
            rt.write(target.with_suffix('.complete.json'),rec)
            # No alias/symlink to the superseded checkpoint remains after migration.
            (f/'events.jsonl').write_text(Path(origin['events_path']).read_text())
            rt.write(f/'migration.json',dict(complete=True,old=origin,new=dict(path=str(target),sha256=sha(target)),
                allowed_changes=['binding','final flag','migration_origin'],optimizer_rng_parameters_preserved=True))
    print('MIGRATED_ALL_12_COMPLETE_STATES',flush=True)

def initialize(variant):
    original.init_dist();rt.precision();torch.set_num_threads(1)
    rank=dist.get_rank() if dist.is_initialized() else 0
    assert (variant=='Static') != dist.is_initialized()
    a=original.make_adapter(variant)
    if variant=='Static':a.basis=a.basis.detach();parameter=torch.nn.Parameter(a.initial_weight().detach());weight=parameter
    else:a.basis=torch.nn.Parameter(a.basis.detach().clone());parameter=a.basis;weight=None
    opt=torch.optim.Adam([parameter],lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    from motionttt.experiments.gem.offline import Geometry,Labels
    g=Geometry();return rank,a,parameter,weight,opt,g,Labels(g)

def load_episode(p,seed,cursor,labels,g,rank):
    ident=p['schedules'][str(seed)][cursor]
    row=next(r for r in rt.rows('train') if r['job']['id']==ident)
    ep,_=rt.load_episode(row);assert ep is not None and ep['contains_labels'] is False and len(ep['supports'])==2
    lab=labels.load(row,ep,training=True) if rank==0 else None
    return ident,ep,lab

def transition(variant,a,parameter,weight,opt,ep,lab,g,p):
    opt.zero_grad(set_to_none=True)
    if variant=='Static':
        pred=a.reconstruct(ep['final'],weight,full=True,differentiable=True)
        h,c,_=math.region_errors(pred,lab,g);value=.5*(h+c);grad=torch.autograd.grad(value,parameter)[0];trace=[]
    else:value,trace,grad=math.meta_function(VARIANTS[variant][1])(a,ep,p['online'],lab,g)
    assert torch.isfinite(value).all() and torch.isfinite(grad).all(),'Nonfinite control; no episode substitution allowed'
    raw=grad.detach().clone();parameter.grad=grad
    norm=torch.nn.utils.clip_grad_norm_([parameter],1.);assert torch.isfinite(norm)
    opt.step();assert torch.isfinite(parameter).all()
    return value,trace,norm,raw

def close(a):
    a.close()
    if dist.is_initialized():dist.barrier();dist.destroy_process_group()

def probe(variant,seed):
    p=bound();rank,a,parameter,weight,opt,g,labels=initialize(variant);f=folder(variant,seed)
    frozen=formal.frozen_state(a);origin=p['origins'][f'{variant}_{seed}'];ident,ep,lab=load_episode(p,seed,128,labels,g,rank)
    with forbid_labels(),torch.no_grad():
        base=a.reconstruct(ep['final'],None,full=True);zero=a.reconstruct(ep['final'],a.initial_weight(),full=True)
        assert torch.equal(base['vertices_world'],zero['vertices_world']) and torch.equal(base['root_world'],zero['root_world'])
    original.restore(Path(origin['path']),a,weight,opt,origin['binding'],rank)
    value,trace,norm,grad=transition(variant,a,parameter,weight,opt,ep,lab,g,p)
    expected=dict(value=float(value),parameter=parameter.detach().cpu().clone(),optimizer=copy.deepcopy(opt.state_dict()),gradient=grad.cpu().clone(),
        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    del value,trace,norm,grad
    original.restore(f/'migrated00128.pt',a,weight,opt,binding(variant,seed),rank)
    value,trace,norm,grad=transition(variant,a,parameter,weight,opt,ep,lab,g,p)
    relative=float((grad.cpu()-expected['gradient']).norm()/expected['gradient'].norm().clamp_min(1e-12))
    difference=float((parameter.detach().cpu()-expected['parameter']).abs().max())
    assert relative<2e-4 and abs(float(value)-expected['value'])<2e-7
    assert torch.allclose(parameter.detach().cpu(),expected['parameter'],atol=2e-7,rtol=2e-6)
    for k,st in expected['optimizer']['state'].items():
        for n,x in st.items():
            y=opt.state_dict()['state'][k][n]
            if torch.is_tensor(x):assert torch.allclose(x,y,atol=2e-7,rtol=2e-6),(k,n)
    assert torch.equal(torch.get_rng_state(),expected['cpu_rng']) and torch.equal(torch.cuda.get_rng_state(),expected['cuda_rng'])
    formal.frozen_check(a,frozen)
    if rank==0:
        rt.write(f/'migration_probe.json',dict(complete=True,variant=variant,seed=seed,episode=ident,updates=129,
            gradient_relative_l2=relative,parameter_max_abs=difference,loss_abs=abs(float(value)-expected['value']),
            optimizer_equal=True,rng_equal=True,zero_exact=True,root_exact=True,frozen_unchanged=True,
            labels_forbidden_online=True,old_checkpoint_sha256=origin['sha256'],new_checkpoint_sha256=sha(f/'migrated00128.pt'),
            plan_sha256=sha(OUT/'plan.json'),host=socket.gethostname()))
        print('MIGRATION_PROBE_PASSED',variant,seed,flush=True)
    close(a)

def train(variant,seed,until):
    p=bound();rank,a,parameter,weight,opt,g,labels=initialize(variant);f=folder(variant,seed)
    assert read(f/'migration_probe.json')['complete']
    frozen=formal.frozen_state(a);bind=binding(variant,seed);initial=p['M11'][str(seed)]['initial_basis_sha256']
    latest=f/'latest.pt';cp=latest if latest.exists() else f/'migrated00128.pt'
    st=original.restore(cp,a,weight,opt,bind,rank);cursor=st['updates'];assert cursor==st['cursor']
    assert st['initial_basis_sha']==initial
    if rank==0:
        events=[json.loads(l) for l in (f/'events.jsonl').read_text().splitlines() if l.strip()]
        orphan=[e for e in events if e['updates']>cursor]
        if orphan:rt.write(f/f'orphan_events_{time.time_ns()}.json',orphan)
        (f/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events if e['updates']<=cursor))
    stopping=[False]
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *_:stopping.__setitem__(0,True))
    run=None
    if rank==0:
        import wandb
        try:
            run=wandb.init(entity='zihao-wu',project='MotionTTT',name=f'GENMO-{variant}-B1024-seed{seed}',
                id=f'genmo1024-20261101-{variant}-s{seed}',dir=str(f),resume='allow',mode=os.environ.get('WANDB_MODE','online'),
                settings=wandb.Settings(init_timeout=30),config=bind)
        except Exception as e:rt.write(f/'wandb_failure.json',dict(type=type(e).__name__,local_events_preserved=True))
    end=min(TARGET,until);begin_session=time.monotonic()
    try:
        while cursor<end:
            flag=torch.tensor(int(stopping[0]),device='cuda')
            if dist.is_initialized():dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            if bool(flag):break
            ident,ep,lab=load_episode(p,seed,cursor,labels,g,rank);begin=time.monotonic()
            value,trace,norm,grad=transition(variant,a,parameter,weight,opt,ep,lab,g,p)
            cursor+=1;formal.frozen_check(a,frozen)
            if variant=='Static':assert original.tensor_sha(a.basis)==initial
            event=dict(updates=cursor,cursor=cursor,id=ident,loss_m=float(value),gradient_norm=float(norm),
                parameter_norm=float(parameter.norm()),seconds=time.monotonic()-begin,inner=trace,
                peak_gib=torch.cuda.max_memory_allocated()/1024**3,host=socket.gethostname(),origin='continued1024')
            if rank==0:
                with (f/'events.jsonl').open('a') as log:log.write(json.dumps(event)+'\n')
                rt.write(f/'status.json',dict(**event,target=TARGET,complete=False));print(json.dumps(event),flush=True)
                if run:run.log({k:v for k,v in event.items() if isinstance(v,(int,float))},step=cursor)
            if cursor%4==0:original.save_state(latest,a,weight,opt,bind,cursor,initial,trace)
            del ep,lab,value,trace,grad
        original.save_state(latest,a,weight,opt,bind,cursor,initial)
        complete=cursor==TARGET
        if complete:original.save_state(f/'final.pt',a,weight,opt,bind,cursor,initial,final=True)
        if rank==0:
            result=dict(complete=complete,session_complete=cursor>=end,updates=cursor,cursor=cursor,target=TARGET,binding=bind,
                session_seconds=time.monotonic()-begin_session,host=socket.gethostname(),
                final_sha256=sha(f/'final.pt') if complete else None)
            rt.write(f/'status.json',result)
            if complete:rt.write(f/'complete.json',result)
            rt.write(f/'sessions'/f'update{cursor:05d}_{time.time_ns()}.json',result)
        if run:run.finish()
        close(a)
        if cursor<end:raise RuntimeError('Session interrupted; complete checkpoint preserved')
    except BaseException as e:
        if rank==0:rt.write(f/'error.json',dict(type=type(e).__name__,message=str(e),updates=cursor,time=time.time()))
        raise

def verify():
    p=bound();records=[]
    for variant in VARIANTS:
        for seed in SEEDS:
            f=folder(variant,seed);cp=f/'final.pt';rec=read(cp.with_suffix('.complete.json'))
            st=torch.load(cp,map_location='cpu',weights_only=False)
            assert rec['sha256']==sha(cp) and st['binding']==binding(variant,seed)
            assert st['final'] and st['updates']==st['cursor']==1024
            param=st['static'] if variant=='Static' else st['basis'];assert tuple(param.shape)==(1024,96) and torch.isfinite(param).all()
            for x in st['optimizer']['state'].values():assert int(x['step'])==1024 and torch.isfinite(x['exp_avg']).all() and torch.isfinite(x['exp_avg_sq']).all()
            events=[json.loads(l) for l in (f/'events.jsonl').read_text().splitlines() if l.strip()]
            assert [e['updates'] for e in events]==list(range(1,1025))
            assert [e['id'] for e in events]==p['schedules'][str(seed)]
            assert read(f/'migration_probe.json')['complete']
            records.append(dict(variant=variant,seed=seed,updates=1024,path=str(cp),sha256=sha(cp)))
    rt.write(OUT/'training_acceptance.json',dict(complete=True,records=records,M11=p['M11'],plan_sha256=sha(OUT/'plan.json')))
    print('ALL_12_CONTROLS_ACCEPTED_1024',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','migrate','probe','train','verify'])
    parser.add_argument('--variant',choices=list(VARIANTS),default='M00');parser.add_argument('--seed',type=int,choices=SEEDS,default=11)
    parser.add_argument('--until-update',type=int,default=1024);args=parser.parse_args()
    if args.action=='probe':probe(args.variant,args.seed)
    elif args.action=='train':train(args.variant,args.seed,args.until_update)
    else:globals()[args.action]()
