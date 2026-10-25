"""Three-seed formal GEM Meta training; immutable historical inputs and code.

One episode per update, two support ranks, exact second-order differentiation.
No final benchmark or performance-dependent checkpoint selection is performed.
"""
import argparse,collections,concurrent.futures,copy,hashlib,json,os,signal,subprocess,sys,time
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import torch.distributed as dist
import gem_constraints_short as old
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure
OUT=ROOT/'assets/runs/gem_meta_formal_v1';SEEDS=[11,29,47];TARGET=1024;SNAPSHOTS=[64,128,256,512,768,1024]
read=lambda p:json.loads(Path(p).read_text())

def sources():
    result=rt.source_binding()
    for f in ['scripts/gem_constraints_short.py','scripts/gem_meta_formal.py','scripts/run_gem_meta_formal.py']:
        result[f]=rt.sha(ROOT/f)
    return result

def bound():
    p=read(OUT/'plan.json');rt.verify_seal()
    assert p['source_hashes']==sources(),'Formal source changed; explicit migration required'
    for f,h in p['upstream_bindings'].items():assert rt.sha(rt.OUT/f)==h,f
    return p

def tensor_sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def online():return dict(read(rt.OUT/'protocol/online.json'),visible_weight=1.,visible_mode='full2d',final_step=3)

class Adapter(old.Adapter):
    def __init__(self):
        super().__init__(rt.config(),1.);rt.precision()
    def reconstruct(self,*args,**kwargs):
        with forbid_labels():return super().reconstruct(*args,**kwargs)
    def support_loss(self,*args,**kwargs):
        error=None;result=None
        try:
            with forbid_labels():result=super().support_loss(*args,**kwargs)
        except AdaptationFailure as exc:error=str(exc)
        if dist.is_initialized():
            errors=[None]*dist.get_world_size();dist.all_gather_object(errors,error)
            error=next((e for e in errors if e),None)
        if error:raise AdaptationFailure(error)
        return result

@lru_cache(maxsize=1024)
def label_cpu(candidate):
    x=read(rt.OUT/'offline_labels.json')[candidate];assert x['split']=='train'
    assert rt.sha(x['labels'])==x['labels_sha256'],'Label checksum mismatch'
    with np.load(x['labels'],allow_pickle=False) as z:return {k:z[k].copy() for k in ['mesh_world','root_world','label_valid','frame_ids']},x

def audit(row):
    ident=row['job']['id'];q=OUT/'input_audit'/(ident+'.json')
    original=rt.OUT/'inputs'/ident/'receipt.json'
    assert rt.sha(original)==rt.sealed_inputs()[ident]['receipt_sha256']
    rec=read(original)
    if rec['status']!='ready' or len(rec.get('support',[]))!=2:
        result=dict(id=ident,eligible=False,reason=rec['status'],receipt_sha=rt.sha(original));rt.write(q,result);return result
    if q.exists():
        result=read(q)
        if result['receipt_sha']==rt.sha(original) and result['episode_sha']==rec['episode_sha256']:
            assert rt.sha(rec['episode'])==rec['episode_sha256'];return result
    ep,_=rt.load_episode(row)
    assert ep is not None and ep['contains_labels'] is False
    lab,index=label_cpu(row['job']['row']['candidate_id'])
    assert np.array_equal(lab['frame_ids'],ep['frame_ids'].numpy()),'Training frame mismatch'
    from motionttt.observations.raster_occlusion import load_mask
    from motionttt.backbones.gem.conditioning import joint_hits
    assert rt.sha(row['deployment_raster'])==rec['deployment_mask_sha256']
    mask=load_mask(row['deployment_raster']);K=ep['final']['K'].numpy();T=ep['final']['T_camera_from_world'].numpy()
    cam=np.einsum('tij,tnj->tni',T[:,:3,:3],lab['mesh_world'])+T[:,None,:3,3]
    hom=np.einsum('tij,tnj->tni',K,cam);uv=hom[...,:2]/hom[...,2:]
    valid=lab['label_valid'];hidden=joint_hits(uv,mask,margin=0)&(cam[...,2]>.01)&valid;clear=valid&~hidden
    result=dict(id=ident,eligible=bool(hidden.any() and clear.any()),reason=None if hidden.any() and clear.any() else 'empty_labeled_region',
       receipt_sha=rt.sha(original),episode_sha=rec['episode_sha256'],label_sha=index['labels_sha256'],
       frame_sha=hashlib.sha256(lab['frame_ids'].tobytes()).hexdigest(),hidden_points=int(hidden.sum()),clear_points=int(clear.sum()))
    rt.write(q,result);return result

def coverage(ids,lookup):
    rs=[lookup[i]['job'] for i in ids]
    return dict(presentations=len(ids),unique_conditions=len(set(ids)),clips=len({r['row']['candidate_id'] for r in rs}),
       sources=len({r['source_group'] for r in rs}),persons=len({r['row']['person_group_id'] for r in rs}),
       motions=len({r['row']['source_motion_id'] for r in rs}),parts=dict(collections.Counter(r['part'] for r in rs)),
       source_counts=dict(collections.Counter(r['source_group'] for r in rs)))

def schedule(rows,seed):
    by={}
    for r in rows:by.setdefault(r['job']['row']['candidate_id'],[]).append(r)
    output=[];used=set();counts=collections.Counter();cycle=0
    while len(output)<5*TARGET:
        moved=False
        for clip in sorted(by,key=lambda x:rt.digest([seed,cycle,x])):
            remaining=[r for r in by[clip] if r['job']['id'] not in used]
            if not remaining:continue
            r=min(remaining,key=lambda r:(counts[r['job']['part']],rt.digest([seed,cycle,r['job']['id']])))
            ident=r['job']['id'];output.append(ident);used.add(ident);counts[r['job']['part']]+=1;moved=True
            if len(output)==5*TARGET:break
        cycle+=1
        if not moved:used.clear()
    return output

def prepare():
    assert not (OUT/'plan.json').exists(),'Run exists; inspect and resume instead'
    rt.verify_seal();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    rows=rt.rows('train');lookup={r['job']['id']:r for r in rows}
    with concurrent.futures.ThreadPoolExecutor(8) as pool:records=list(pool.map(audit,rows))
    eligible=[lookup[r['id']] for r in records if r['eligible']]
    assert eligible
    schedules={str(s):schedule(eligible,s) for s in SEEDS}
    dev=[];groups={}
    for r in rt.rows('development'):
        q=read(rt.OUT/'inputs'/r['job']['id']/'receipt.json')
        if q['status']=='ready' and len(q.get('support',[]))==2:groups.setdefault(r['job']['source_group'],[]).append(r)
    for group in sorted(groups,key=rt.digest)[:12]:dev.append(min(groups[group],key=lambda r:rt.digest(r['job']['id']))['job']['id'])
    assert len(dev)==12
    cfg=online();assert cfg['inner_steps']==3 and cfg['inner_lr']==.03 and cfg['inner_clip'] is None
    p=dict(version='gem_meta_formal_v1',date=time.strftime('%Y-%m-%d'),created=time.time(),seeds=SEEDS,target=TARGET,max_attempts=5*TARGET,
      source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_hashes=sources(),
      upstream_bindings={f:rt.sha(rt.OUT/f) for f in ['plan.json','protocol/seal.json','protocol/inputs.json','protocol/online.json','offline_labels.json']},
      backbone=rt.config(),online=cfg,outer=dict(kind='balanced_hidden_clear',hidden_weight=.5,clear_weight=.5,points=595,root_centered=True),
      optimizer=dict(kind='Adam',lr=3e-4,betas=[.9,.999],eps=1e-8,weight_decay=0.,clip=1.),
      schedules=schedules,schedule_sha={s:rt.digest(x) for s,x in schedules.items()},initialization='fresh fixed QR seed20261005; seeds only alter episode order',
      eligible_ids=[r['job']['id'] for r in eligible],excluded=[r for r in records if not r['eligible']],
      coverage={s:coverage(x[:TARGET],lookup) for s,x in schedules.items()},pool=coverage([r['job']['id'] for r in eligible],lookup),
      development_panel=dev,monitor_steps=[256,512,1024],snapshots=SNAPSHOTS,world_size=2,episodes_per_update=1,
      scope='Training and bounded observed-development monitoring only; final benchmark pending',
      selection='Final1024 for every seed; no checkpoint, seed or hyperparameter selection from monitor labels')
    rt.write(OUT/'plan.json',p);rt.write(OUT/'status.json',dict(stage='prepared',training_complete=False,evaluation_ready=False))
    print('PREPARED',json.dumps(dict(pool=p['pool'],coverage=p['coverage'],excluded=len(p['excluded']))),flush=True)

def binding(seed):
    p=bound();return dict(plan_sha=rt.sha(OUT/'plan.json'),source_hashes=p['source_hashes'],seed=seed,world_size=2,
      online=p['online'],outer=p['outer'],target=TARGET,backbone=p['backbone'],schedule_sha=p['schedule_sha'][str(seed)])

def frozen_state(a):return {n:(v.data_ptr(),v._version,v.requires_grad) for n,v in a.model.named_parameters()}
def frozen_check(a,state):
    assert all((v.data_ptr(),v._version,v.requires_grad)==state[n] and v.grad is None for n,v in a.model.named_parameters()),'Frozen parameters changed'

def save_state(path,a,opt,bind,cursor,updates,initial_sha,trace=None,final=False):
    rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state());rngs=[None]*dist.get_world_size() if dist.is_initialized() else [rng]
    if dist.is_initialized():dist.all_gather_object(rngs,rng)
    if not dist.is_initialized() or dist.get_rank()==0:
        state=dict(binding=bind,basis=a.basis.detach().cpu(),optimizer=opt.state_dict(),cursor=cursor,updates=updates,
                   rng=rngs,initial_basis_sha=initial_sha,trace=trace,final=final)
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial');torch.save(state,tmp);os.replace(tmp,path)
        rt.write(path.with_suffix('.complete.json'),dict(complete=True,final=final,updates=updates,cursor=cursor,sha256=rt.sha(path),binding=bind))
    if dist.is_initialized():dist.barrier()

def restore(path,a,opt,bind,rank):
    path=Path(path);r=read(path.with_suffix('.complete.json'));assert rt.sha(path)==r['sha256']
    state=torch.load(path,map_location='cpu',weights_only=False);assert state['binding']==bind,'Resume binding mismatch'
    assert torch.isfinite(state['basis']).all() and tuple(state['basis'].shape)==(1024,96)
    a.basis.data.copy_(state['basis'].cuda());opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'][rank]['cpu']);torch.cuda.set_rng_state(state['rng'][rank]['cuda'])
    return state

def init_dist():
    from datetime import timedelta
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    assert dist.get_world_size()==2

def math_smoke():
    p=bound();torch.manual_seed(17)
    class Toy:
        def __init__(self):self.basis=torch.nn.Parameter(torch.randn(4,2,dtype=torch.float64)*.2)
        def initial_weight(self):return torch.zeros(4,2,dtype=torch.float64,requires_grad=True)
        def reconstruct(self,r,w,**kw):return dict(vertices_world=torch.tanh(r['x']+torch.sin((r['x']@self.basis)@w.T))[...,:3])
        def support_loss(self,ep,w,mode):return torch.stack([(self.reconstruct(r,w)['vertices_world'][...,:2]-r['y']).square().mean() for r in ep['supports']]).mean(),[]
    class Geometry:
        def sparse(self,x):return x
        def root(self,x):return x.mean(1)
    a=Toy();ep=dict(contains_labels=False,supports=[dict(x=torch.randn(2,11,4,dtype=torch.float64),y=torch.randn(2,11,2,dtype=torch.float64)) for _ in range(2)],final=dict(x=torch.randn(2,11,4,dtype=torch.float64)))
    valid=torch.ones(2,11,dtype=torch.bool);hidden=valid.clone();hidden[:,5:]=False
    label=dict(sparse=torch.randn(2,11,3,dtype=torch.float64),root=torch.zeros(2,3,dtype=torch.float64),valid=valid,hidden=hidden)
    cfg=dict(inner_steps=3,inner_lr=.07,inner_clip=None,loss_mode='similarity')
    w,_=adapt_episode(a,ep,cfg,meta=True);pred=a.reconstruct(ep['final'],w);h,c,_=old.region_errors(pred,label,Geometry());ref=torch.autograd.grad(.5*(h+c),a.basis)[0]
    _,_,actual=old.meta_function('balanced')(a,ep,cfg,label,Geometry());assert torch.allclose(ref,actual,atol=1e-11,rtol=1e-10)
    rt.write(OUT/'preflight/math.json',dict(complete=True,balanced_three_step_second_order=True,max_abs=float((ref-actual).abs().max())))

def reference():
    from motionttt.experiments.gem.offline import Geometry,Labels
    p=bound();rt.precision();a=Adapter();a.basis=torch.nn.Parameter(a.basis.clone());state=frozen_state(a)
    row=next(r for r in rt.rows('train') if r['job']['id']==p['schedules']['11'][0]);ep,_=rt.load_episode(row);g=Geometry();lab=Labels(g).load(row,ep,training=True)
    with forbid_labels(),torch.no_grad():
        native=a.sample(ep['final'],None);zero=a.sample(ep['final'],a.initial_weight())
        assert torch.equal(native['pred_x'],zero['pred_x'])
        n=a.reconstruct(ep['final'],None,full=True);z=a.reconstruct(ep['final'],a.initial_weight(),full=True)
        assert torch.equal(n['root_world'],z['root_world'])
    w=a.initial_weight();loss,_=a.support_loss(ep,w,'similarity');wg=torch.autograd.grad(loss,w)[0].detach()
    value,trace,meta=old.meta_function('balanced')(a,ep,p['online'],lab,g)
    assert torch.isfinite(meta).all() and meta.norm()>0;frozen_check(a,state)
    q=OUT/'preflight/reference.pt';q.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(gradient=meta.cpu(),support_gradient=wg.cpu(),value=float(value),initial_sha=tensor_sha(a.basis),root=n['root_world'].cpu()),q)
    rt.write(OUT/'preflight/reference.json',dict(complete=True,id=row['job']['id'],sha=rt.sha(q),zero_exact=True,root_exact=True,labels_forbidden_online=True,frozen_unchanged=True))
    a.close()

def distributed_smoke():
    from motionttt.experiments.gem.offline import Geometry,Labels
    init_dist();rank=dist.get_rank();p=bound();rt.precision();a=Adapter();a.basis=torch.nn.Parameter(a.basis.clone());state=frozen_state(a)
    torch.manual_seed(11);initial_sha=tensor_sha(a.basis);g=Geometry();labels=Labels(g)
    row=next(r for r in rt.rows('train') if r['job']['id']==p['schedules']['11'][0]);ep,_=rt.load_episode(row);lab=labels.load(row,ep,training=True) if rank==0 else None
    w=a.initial_weight();single=dict(ep,supports=[ep['supports'][rank]]);v,_=a.support_loss(single,w,'similarity');wg=torch.autograd.grad(v,w)[0].detach();dist.all_reduce(wg);wg/=2
    ref=torch.load(OUT/'preflight/reference.pt',map_location='cpu',weights_only=False)
    assert initial_sha==ref['initial_sha'];assert torch.allclose(wg.cpu(),ref['support_gradient'],atol=2e-5,rtol=2e-4)
    opt=torch.optim.Adam([a.basis],lr=3e-4);cfg=p['online'];bind=dict(preflight=True,plan_sha=rt.sha(OUT/'plan.json'))
    start=time.monotonic();value,trace,grad=old.meta_function('balanced')(a,ep,cfg,lab,g)
    relative=float((grad.cpu()-ref['gradient']).norm()/ref['gradient'].norm().clamp_min(1e-12));assert relative<2e-4,relative
    a.basis.grad=grad;torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step()
    path=OUT/'preflight/resume.pt';save_state(path,a,opt,bind,1,1,initial_sha)
    probe=(torch.rand(8),torch.rand(8,device='cuda'))
    value,trace,grad=old.meta_function('balanced')(a,ep,cfg,lab,g);a.basis.grad=grad;torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step()
    expected=a.basis.detach().clone();expected_opt=copy.deepcopy(opt.state_dict())
    restore(path,a,opt,bind,rank);actual_probe=(torch.rand(8),torch.rand(8,device='cuda'));assert all(torch.equal(x,y) for x,y in zip(probe,actual_probe))
    value,trace,grad=old.meta_function('balanced')(a,ep,cfg,lab,g);a.basis.grad=grad;torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step()
    diff=float((a.basis-expected).abs().max());assert torch.allclose(a.basis,expected,atol=2e-7,rtol=2e-6),diff
    for k,v in expected_opt['state'].items():
        for key,x in v.items():
            y=opt.state_dict()['state'][k][key]
            if isinstance(x,torch.Tensor):assert torch.allclose(x,y,atol=2e-7,rtol=2e-6)
    frozen_check(a,state)
    if rank==0:rt.write(OUT/'preflight/distributed.json',dict(complete=True,gradient_relative_l2=relative,resume_max_abs=diff,
       rank_rng_exact=True,frozen_unchanged=True,initial_sha=initial_sha,seconds=time.monotonic()-start,nominal_seconds_per_update=(time.monotonic()-start)/3))
    a.close();dist.barrier();dist.destroy_process_group()

def train(seed):
    from motionttt.experiments.gem.offline import Geometry,Labels
    init_dist();rank=dist.get_rank();p=bound();assert seed in SEEDS
    assert read(OUT/'preflight/distributed.json')['complete'] and read(OUT/'preflight/math.json')['complete']
    rt.precision();a=Adapter();a.basis=torch.nn.Parameter(a.basis.clone());state=frozen_state(a);initial_sha=tensor_sha(a.basis);initial_basis=a.basis.detach().clone()
    assert initial_sha==read(OUT/'preflight/distributed.json')['initial_sha']
    torch.manual_seed(seed);opt=torch.optim.Adam([a.basis],lr=3e-4);geometry=Geometry();labels=Labels(geometry);bind=binding(seed)
    folder=OUT/'training'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);latest=folder/'latest.pt';cursor=updates=0
    if latest.exists():
        st=restore(latest,a,opt,bind,rank);cursor=st['cursor'];updates=st['updates'];assert st['initial_basis_sha']==initial_sha
        if rank==0:
            logs=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
            orphan=[x for x in logs if x['cursor']>cursor]
            if orphan:rt.write(folder/f'orphan_events_before_resume_{time.time_ns()}.json',orphan)
            (folder/'events.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in logs if x['cursor']<=cursor))
    logger=None
    if rank==0:
        import wandb
        logger=wandb.init(entity='zihao-wu',project='MotionTTT',name=f'GEM-HV-formal-seed{seed}',id=f'gem-meta-formal-v1-seed{seed}',
           dir=str(folder),mode=os.environ.get('WANDB_MODE','offline'),resume='allow' if os.environ.get('WANDB_MODE')!='offline' else None,
           config=dict(binding=bind,training_only_3d=True))
        rt.write(folder/'initialization.json',dict(initial_basis_sha=initial_sha,fresh=not latest.exists(),seed=seed,basis_seed=20261005))
    stop=[False]
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *args:stop.__setitem__(0,True))
    lookup={r['job']['id']:r for r in rt.rows('train')};start=time.monotonic();failures=0
    try:
        while updates<TARGET and cursor<p['max_attempts']:
            flag=torch.tensor(int(stop[0]),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            if flag:break
            ident=p['schedules'][str(seed)][cursor];cursor+=1;begin=time.monotonic();opt.zero_grad(set_to_none=True)
            ep,_=rt.load_episode(lookup[ident]);assert ep is not None
            lab=labels.load(lookup[ident],ep,training=True) if rank==0 else None
            try:value,inner,grad=old.meta_function('balanced')(a,ep,p['online'],lab,geometry)
            except AdaptationFailure as exc:
                if str(exc) not in ['Nonpositive depth','No visible constraint observations','No visible anchor in a target frame','Overlapping anchors/targets or no targets']:raise
                failures+=1
                if rank==0:
                    with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(dict(skipped=True,cursor=cursor,updates=updates,id=ident,reason=str(exc)))+'\n')
                save_state(latest,a,opt,bind,cursor,updates,initial_sha)
                continue
            assert torch.isfinite(value).all() and torch.isfinite(grad).all(),'Nonfinite Meta state'
            a.basis.grad=grad;norm=torch.nn.utils.clip_grad_norm_([a.basis],1.);assert torch.isfinite(norm)
            opt.step();updates+=1;assert torch.isfinite(a.basis).all();frozen_check(a,state)
            event=dict(updates=updates,cursor=cursor,id=ident,source=lookup[ident]['job']['source_group'],loss_m=float(value),
               gradient_norm=float(norm),basis_norm=float(a.basis.norm()),basis_change=float((a.basis.detach()-initial_basis).norm()),
               inner=inner,seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/1024**3)
            if rank==0:
                with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                rt.write(folder/'status.json',dict(**event,target=TARGET,complete=False,session_elapsed=time.monotonic()-start));print(json.dumps(event),flush=True)
                if logger:logger.log({k:v for k,v in event.items() if isinstance(v,(int,float))},step=updates)
            if updates%4==0:save_state(latest,a,opt,bind,cursor,updates,initial_sha,inner)
            if updates in SNAPSHOTS:save_state(folder/f'update{updates:05d}.pt',a,opt,bind,cursor,updates,initial_sha,inner)
            del ep,lab,grad
        complete=updates==TARGET;save_state(latest,a,opt,bind,cursor,updates,initial_sha)
        if complete:save_state(folder/'final.pt',a,opt,bind,cursor,updates,initial_sha,final=True)
        if rank==0:
            rt.write(folder/('complete.json' if complete else 'partial.json'),dict(complete=complete,updates=updates,cursor=cursor,
                final_sha=rt.sha(folder/'final.pt') if complete else None,initial_basis_sha=initial_sha,session_seconds=time.monotonic()-start))
        if logger:logger.finish()
        a.close();dist.barrier();dist.destroy_process_group()
        if not complete:raise RuntimeError('Training interrupted before final effective budget')
    except BaseException as exc:
        if rank==0:rt.write(folder/'error.json',dict(error=repr(exc),updates=updates,cursor=cursor,time=time.time(),latest_preserved=latest.exists()))
        raise

def load_for_evaluation(seed,step=1024):
    p=bound();path=OUT/'training'/f'seed{seed}'/('final.pt' if step==1024 else f'update{step:05d}.pt')
    rec=read(path.with_suffix('.complete.json'));assert rec['updates']==step and rt.sha(path)==rec['sha256']
    st=torch.load(path,map_location='cpu',weights_only=False);assert st['binding']==binding(seed)
    if step==1024:assert st['final']
    a=Adapter();a.basis=st['basis'].cuda();return a,p['online'],dict(path=str(path),sha=rt.sha(path),updates=step,binding=st['binding'])

def monitor(seed,step,rank,workers):
    from motionttt.experiments.gem.offline import Geometry,Labels
    from gem_ttt_diagnosis import score
    p=bound();rt.precision();a,cfg,cp=load_for_evaluation(seed,step);g=Geometry();labels=Labels(g)
    lookup={r['job']['id']:r for r in rt.rows('development')}
    for ident in p['development_panel'][rank::workers]:
        folder=OUT/'monitor'/f'seed{seed}'/f'update{step:05d}';q=folder/(ident+'.json')
        if q.exists():assert read(q)['checkpoint_sha']==cp['sha'];continue
        row=lookup[ident];ep,inp=rt.load_episode(row)
        with forbid_labels():
            try:w,trace=adapt_episode(a,ep,cfg);fallback=None
            except AdaptationFailure as exc:
                if 'Nonfinite' in str(exc) or 'Invalid projection' in str(exc):raise
                w=None;trace=[];fallback=str(exc)
            with torch.no_grad():pred=a.reconstruct(ep['final'],w,full=True)
        lab=labels.load(row,ep,full=True)
        with torch.no_grad():metrics=score(pred,lab,g,ep,row)
        rt.write(q,dict(id=ident,source=row['job']['source_group'],seed=seed,step=step,checkpoint_sha=cp['sha'],metrics=metrics,
                        trace=trace,fallback=fallback,labels_read_online=False,observed_development_only=True,no_checkpoint_selection=True))
    a.close()

def verify(seed):
    p=bound();rt.precision();a,cfg,cp=load_for_evaluation(seed);frozen=frozen_state(a)
    ident=p['development_panel'][0];row=next(r for r in rt.rows('development') if r['job']['id']==ident);ep,inp=rt.load_episode(row)
    with forbid_labels():
        with torch.no_grad():base=a.reconstruct(ep['final'],None,full=True);zero=a.reconstruct(ep['final'],a.initial_weight(),full=True)
        assert torch.equal(base['root_world'],zero['root_world'])
        for k in base['parameters']:assert torch.equal(base['parameters'][k],zero['parameters'][k])
        w,trace=adapt_episode(a,ep,cfg)
        with torch.no_grad():pred=a.reconstruct(ep['final'],w,full=True)
        assert torch.equal(base['root_world'],pred['root_world']) and pred['vertices_world'].shape[1]==10475
        assert all(torch.isfinite(x).all() for x in pred['parameters'].values())
        assert torch.isfinite(pred['vertices_world']).all() and len(trace)==3
    frozen_check(a,frozen)
    for s in SEEDS:
        path=OUT/'training'/f'seed{s}'/'initialization.json'
        assert read(path)['initial_basis_sha']==read(OUT/'preflight/distributed.json')['initial_sha']
    st=torch.load(cp['path'],map_location='cpu',weights_only=False);assert len(st['rng'])==2 and st['optimizer']['state']
    logs=[json.loads(x) for x in (Path(cp['path']).parent/'events.jsonl').read_text().splitlines()]
    attempts=logs;logs=[x for x in logs if not x.get('skipped')]
    assert len(logs)==1024 and [x['updates'] for x in logs]==list(range(1,1025))
    assert [x['id'] for x in attempts]==p['schedules'][str(seed)][:st['cursor']]
    report=dict(complete=True,seed=seed,checkpoint=cp,initial_basis_sha=st['initial_basis_sha'],updates=1024,
       finite=True,root_exact=True,zero_step_exact=True,labels_read_online=False,body_vertices=10475,frozen_unchanged=True,
       coverage=coverage([x['id'] for x in logs],{r['job']['id']:r for r in rt.rows('train')}),mean_seconds=float(np.mean([x['seconds'] for x in logs])))
    rt.write(OUT/'verification'/f'seed{seed}.json',report);a.close()

def accept():
    p=bound();records={str(s):read(OUT/'verification'/f'seed{s}.json') for s in SEEDS};assert all(x['complete'] for x in records.values())
    monitors={}
    for seed in SEEDS:
        for step in p['monitor_steps']:
            rs=[read(OUT/'monitor'/f'seed{seed}'/f'update{step:05d}'/(i+'.json')) for i in p['development_panel']]
            assert len(rs)==12;monitors[f'{seed}_{step}']=dict(conditions=12,mean_hidden_mm=float(np.mean([r['metrics']['pve_h_mm'] for r in rs])))
    manifest=dict(complete=True,training_complete=True,evaluation_ready=True,benchmark_complete=False,plan_sha=rt.sha(OUT/'plan.json'),
        backbone=p['backbone'],online=p['online'],outer=p['outer'],seeds=SEEDS,checkpoints={s:x['checkpoint'] for s,x in records.items()},
        initial_basis_sha=records['11']['initial_basis_sha'],source_hashes=p['source_hashes'],load_entry='scripts/gem_meta_formal.py:load_for_evaluation',
        monitor_summary=monitors,selection=p['selection'],completed=time.time())
    rt.write(OUT/'evaluation_ready.json',manifest);rt.write(OUT/'training_acceptance.json',dict(complete=True,records=records,manifest_sha=rt.sha(OUT/'evaluation_ready.json')))
    update_docs('complete');rt.write(OUT/'status.json',dict(stage='complete',training_complete=True,evaluation_ready=True,benchmark_complete=False))
    print('TRAINING_ACCEPTED_ALL_THREE_SEEDS',flush=True)

def update_docs(stage):
    p=bound();lines=['## 29. GENMO Balanced Meta Formal Training','',f'更新：{time.strftime("%Y-%m-%d")}。状态：{stage}；仅正式训练及固定开发面板监控，最终benchmark待运行。','',
      '三个训练顺序种子11/29/47共享初始正交基底20261005；每个种子目标1024有效更新，独立双卡支持平均，单episode外环。在线Similarity恢复+Raw Visible、λ1、SGD K3/LR0.03；外环0.5 Hidden+0.5 Clear；Adam LR3e-4/clip1；FP32完整50步；骨干及根轨迹冻结。','',
      f'复用输入池：{p["pool"]["clips"]}片段、{p["pool"]["unique_conditions"]}条件、{p["pool"]["sources"]}关联组。先覆盖片段再使用未呈现条件；不按泄漏关联组等权过采样。各完整顺序及覆盖计数见plan.json。','',
      '| Seed | Effective Meta Updates | Unique Clips | Unique Conditions | Weight Status |','|---|---:|---:|---:|---|']
    for seed in SEEDS:
        folder=OUT/'training'/f'seed{seed}';r=read(folder/'status.json') if (folder/'status.json').exists() else {};v=read(OUT/'verification'/f'seed{seed}.json') if (OUT/'verification'/f'seed{seed}.json').exists() else None
        lines.append(f'| {seed} | {1024 if v else r.get("updates",0)} | {v["coverage"]["clips"] if v else "TBD"} | {v["coverage"]["unique_conditions"] if v else "TBD"} | {"Verified final1024" if v else "Training / pending"} |')
    lines+=['','固定256/512/1024步、12已观察开发来源的面板仅监控，不挑权重或调参。三个最终模型后续分别评测，不做权重/预测集成。训练完成不代表已证明收敛、三维收益或完成正式benchmark。',
       '',f'运行资产：assets/runs/gem_meta_formal_v1；计划SHA：{rt.sha(OUT/"plan.json")}。历史训练和评价数据保留。','']
    section='\n'.join(lines);marker='## 29. GENMO Balanced Meta Formal Training'
    for dest in [ROOT/'skills/experiment.md',ROOT/'skills/reference/experiment.md',ROOT/'skills/validation/080_20261025_gem_meta_outer_constraint_budget_results.md']:
        text=dest.read_text()
        if marker in text:text=text[:text.index(marker)].rstrip()
        dest.write_text(text.rstrip()+'\n\n'+section)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','math_smoke','reference','distributed_smoke','train','monitor','verify','accept','docs'])
    p.add_argument('--seed',type=int,default=11);p.add_argument('--step',type=int,default=1024);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.action in ['train','verify']:globals()[a.action](a.seed)
    elif a.action=='monitor':monitor(a.seed,a.step,a.rank,a.workers)
    elif a.action=='docs':update_docs('running')
    else:globals()[a.action]()
