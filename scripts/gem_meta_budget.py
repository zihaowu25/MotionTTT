"""Paired outer-region and finite training-budget experiment, without test labels online.

Historical scripts and checkpoints are immutable. Ordinary SGD is used for both
Meta training and primary inference; optional inference-only cap is separate.
"""
import argparse, concurrent.futures, hashlib, json, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import torch.distributed as dist
import gem_constraints_short as old
from motionttt.experiments.gem import runtime as rt
from motionttt.ttt.episodic import AdaptationFailure,adapt_episode
from motionttt.experiments.gem.inference import forbid_labels
OUT=ROOT/'assets/runs/gem_meta_budget_v1'
OLD=old.OUT
REFERENCE=ROOT/'assets/runs/gem_stability_confirmation_v2'
JOBS={
 'H_s11_n128':dict(mode='hidden',seed=11,target=128,parent='coverage_visible'),
 'HV_s11_n128':dict(mode='balanced',seed=11,target=128,parent='coverage_both'),
 'H_s29_n64':dict(mode='hidden',seed=29,target=64,parent=None),
 'HV_s29_n64':dict(mode='balanced',seed=29,target=64,parent=None),
}
METHODS=['g0','fixed_visible','H_s11_n64','HV_s11_n64',*JOBS]
METRICS=['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s',
 'velocity_mm_s','acceleration_mm_s2','boundary_acceleration_mm_s2']
def read(p):return json.loads(Path(p).read_text())
def files():
 names=['scripts/gem_meta_budget.py','scripts/run_gem_meta_budget.py','scripts/render_gem_meta_budget.py',
 'scripts/gem_constraints_short.py','scripts/gem_ttt_diagnosis.py',
 'motionttt/experiments/gem/training.py','motionttt/backbones/gem/adapter.py',
 'motionttt/ttt/objectives.py','motionttt/ttt/episodic.py']
 return {n:rt.sha(ROOT/n) for n in names}
def bound():
 p=read(OUT/'plan.json');assert p['source_hashes']==files(),'Bound source changed'
 assert p['old_plan_sha']==rt.sha(OLD/'plan.json')
 assert p['seal_sha']==rt.sha(rt.OUT/'protocol/seal.json')
 assert p['online_sha']==rt.sha(rt.OUT/'protocol/online.json')
 for mode,name in [('hidden','coverage_visible'),('balanced','coverage_both')]:
  assert p['parents'][mode]['sha']==rt.sha(OLD/'training'/name/'final.pt')
 return p

def prepare():
 rt.verify_seal();prior=read(OLD/'plan.json');rows=rt.rows('train')
 def inspect(r):
  q=rt.OUT/'inputs'/r['job']['id']/'receipt.json'
  if not q.exists():return None
  assert rt.sha(q)==rt.sealed_inputs()[r['job']['id']]['receipt_sha256']
  x=read(q);return r if x['status']=='ready' and len(x.get('support',[]))==2 else None
 with concurrent.futures.ThreadPoolExecutor(16) as pool:good=[r for r in pool.map(inspect,rows) if r]
 index={r['job']['id']:r for r in good};first=list(prior['schedule']);used={index[i]['job']['row']['candidate_id'] for i in first}
 strata={}
 for r in sorted(good,key=lambda x:rt.digest([20261024,x['job']['id']])):
  if r['job']['row']['candidate_id'] in used:continue
  k=(r['job']['row']['source_rendering_batch'],r['job']['part']);strata.setdefault(k,[]).append(r)
 extra=[];keys=sorted(strata,key=lambda k:rt.digest(list(k)))
 while len(extra)<128 and any(strata.values()):
  for k in keys:
   while strata[k]:
    r=strata[k].pop(0);video=r['job']['row']['candidate_id']
    if video not in used:used.add(video);extra.append(r['job']['id']);break
   if len(extra)==128:break
 assert len(first)==64 and len(extra)==128
 parents={}
 for mode,name in [('hidden','coverage_visible'),('balanced','coverage_both')]:
  q=OLD/'training'/name/'final.pt';receipt=read(q.with_suffix('.complete.json'))
  assert receipt['updates']==64 and receipt['cursor']==64 and rt.sha(q)==receipt['sha256']
  parents[mode]=dict(path=str(q),sha=receipt['sha256'],receipt_sha=rt.sha(q.with_suffix('.complete.json')),
   events_sha=rt.sha(q.parent/'events.jsonl'))
 schedules={'11':first+extra,'29':sorted(first,key=lambda i:rt.digest([29,i]))+extra}
 g={r['job']['id']:r for r in rt.rows('development')};reps=[];seen=set()
 for r in sorted(g.values(),key=lambda r:rt.digest(r['job']['source_group'])):
  if r['job']['source_group'] not in seen and rt.sealed_inputs()[r['job']['id']]['status']=='ready':
   seen.add(r['job']['source_group']);reps.append(r['job']['id'])
  if len(reps)==4:break
 now=time.time()
 plan=dict(version='gem_meta_budget_v1',date='2026-10-24',started=now,deadline=now+4*3600,
  training_deadline=now+9900,source_commit=os.popen('git rev-parse HEAD').read().strip(),
  source_hashes=files(),old_plan_sha=rt.sha(OLD/'plan.json'),seal_sha=rt.sha(rt.OUT/'protocol/seal.json'),
  online_sha=rt.sha(rt.OUT/'protocol/online.json'),parents=parents,jobs=JOBS,schedules=schedules,
  development_ids=list(g),visual_representatives=reps,
  train_conditions=len(good),train_unique_videos=len({r['job']['row']['candidate_id'] for r in good}),
  training_pool_first64=first,added_pool=extra,methods=METHODS,
  selection='Final declared update only; no performance-based checkpoint or seed selection',
  inner='2 remasked RGB supports, raw visible lambda1, similarity recovery, K3 SGD lr0.03, no Cap, full50 FP32',
  outer='Hidden only vs 0.5 Hidden + 0.5 Clear root-centered 595 points; 3D labels offline only',
  comparisons=['HV_s11_n128 vs H_s11_n128','HV_s29_n64 vs H_s29_n64',
   'H_s11_n128 vs H_s11_n64','HV_s11_n128 vs HV_s11_n64',
   'H_s11_n128 vs fixed_visible','HV_s11_n128 vs fixed_visible'],
  limits=['Observed development, not unseen testing','Seed29 has 64 updates; not pooled with seed11 128',
   '64 to128 jointly increases training presentations and unique clips, not a pure step-only intervention',
   'Optional Cap inference is not bounded Meta training'],
  time_cutoff='If training deadline reached, save both-rank RNG and mark partial. Never label partial as 128/64 complete')
 target=OUT/'plan.json'
 if target.exists():raise RuntimeError('Plan already exists: inspect existing executor before resuming')
 rt.write(target,plan);print(json.dumps({k:plan[k] for k in ['version','deadline','train_conditions','train_unique_videos','comparisons']}),flush=True)

def train(name):
 from datetime import timedelta
 torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=timedelta(minutes=20))
 rank=dist.get_rank();primary=rank==0;rt.precision();rt.verify_seal();p=bound();job=JOBS[name]
 folder=OUT/'training'/name;folder.mkdir(parents=True,exist_ok=True)
 binding=dict(plan_sha=rt.sha(OUT/'plan.json'),source_hashes=p['source_hashes'],job=name,world_size=2,
  original_parent_sha=p['parents'][job['mode']]['sha'] if job['parent'] else None)
 a=old.Adapter(rt.config(),1.);a.basis=torch.nn.Parameter(a.basis.detach().clone())
 initial=a.basis.detach().clone();optimizer=torch.optim.Adam([a.basis],lr=3e-4)
 cfg=read(rt.OUT/'protocol/online.json');assert cfg['inner_clip'] is None and cfg['inner_steps']==3
 from motionttt.experiments.gem.offline import Geometry,Labels
 geometry=Geometry();labels=Labels(geometry);gradient_fn=old.meta_function(job['mode'])
 torch.manual_seed(job['seed']);cursor=updates=0;seen=set();parent=None
 latest=folder/'latest.pt'
 if latest.exists():
  q=read(latest.with_suffix('.complete.json'));assert q['sha256']==rt.sha(latest)
  state=torch.load(latest,map_location='cpu',weights_only=False);assert state['binding']==binding
 elif job['parent']:
  parent=Path(p['parents'][job['mode']]['path']);state=torch.load(parent,map_location='cpu',weights_only=False)
  assert state['binding']['plan_sha']==p['old_plan_sha'] and state['updates']==64
 else:state=None
 if state is not None:
  a.basis.data.copy_(state['basis'].cuda());optimizer.load_state_dict(state['optimizer'])
  cursor=state['cursor'];updates=state['updates'];seen=set(state['seen'])
  rng=state['rng'][rank];torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'])
 def save(final=False):
  local=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state());rngs=[None,None];dist.all_gather_object(rngs,local)
  if primary:
   state=dict(binding=binding,basis=a.basis.detach().cpu(),optimizer=optimizer.state_dict(),cursor=cursor,
    updates=updates,seen=sorted(seen),rng=rngs,job=job,parent=str(parent) if parent else None)
   paths=[latest]+([folder/'final.pt'] if final else [])
   if updates%32==0:paths.append(folder/f'update{updates:05d}.pt')
   for q in paths:
    tmp=q.with_suffix('.partial');torch.save(state,tmp);os.replace(tmp,q)
    rt.write(q.with_suffix('.complete.json'),dict(binding=binding,sha256=rt.sha(q),cursor=cursor,updates=updates,final=final))
 run=None
 if primary:
  import wandb
  run=wandb.init(entity='zihao-wu',project='MotionTTT',name='GEM-meta-budget-'+name,
   id='gem-meta-budget-v1-'+name,dir=str(folder),mode=os.environ.get('WANDB_MODE','offline'),
   config=dict(job=job,binding=binding,training_only_3d=True))
  rt.write(folder/'migration.json',dict(parent=str(parent) if parent else None,parent_updates=updates,
   optimizer_restored=state is not None,per_rank_rng_restored=state is not None,complete=False))
 lookup={r['job']['id']:r for r in rt.rows('train')};schedule=p['schedules'][str(job['seed'])]
 start=time.monotonic();cutoff=False
 while updates<job['target'] and cursor<len(schedule):
  if time.time()>p['training_deadline']:cutoff=True;break
  ident=schedule[cursor];cursor+=1;row=lookup[ident];episode,_=rt.load_episode(row)
  begin=time.monotonic();optimizer.zero_grad(set_to_none=True);label=None
  try:
   if episode is None:raise AdaptationFailure('Training input unavailable')
   label=labels.load(row,episode,training=True)
   value,trace,gradient=gradient_fn(a,episode,cfg,label,geometry)
   a.basis.grad=gradient;norm=torch.nn.utils.clip_grad_norm_([a.basis],1.)
   if not torch.isfinite(norm):raise AdaptationFailure('Nonfinite outer gradient')
   optimizer.step();updates+=1;seen.add(ident)
   event=dict(cursor=cursor,updates=updates,id=ident,outer_loss_m=float(value),gradient_norm=float(norm),
    basis_norm=float(a.basis.norm()),basis_relative_change=float((a.basis-initial).norm()/initial.norm()),
    inner=trace,seconds=time.monotonic()-begin,unique_conditions=len(seen),
    peak_gib=torch.cuda.max_memory_allocated()/1024**3)
  except AdaptationFailure as exc:event=dict(cursor=cursor,updates=updates,id=ident,failure=str(exc),seconds=time.monotonic()-begin)
  if primary:
   with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
   rt.write(folder/'status.json',dict(**event,target=job['target'],elapsed_seconds=time.monotonic()-start,complete=False))
   print(json.dumps(event),flush=True)
   if run:run.log({k:v for k,v in event.items() if isinstance(v,(int,float))},step=cursor)
  if updates%4==0:save()
  del episode,label
 complete=updates==job['target'];save(final=complete)
 if primary:
  rt.write(folder/('complete.json' if complete else 'partial.json'),dict(binding=binding,updates=updates,cursor=cursor,
   target=job['target'],complete=complete,time_cutoff=cutoff,unique_conditions=len(seen),
   final_sha=rt.sha(folder/'final.pt') if complete else None,elapsed_seconds=time.monotonic()-start))
 if run:run.finish()
 a.close();dist.barrier();dist.destroy_process_group()
 if not complete:raise RuntimeError('Declared effective update budget incomplete')

def checkpoint(name):
 if name in ['g0','fixed_visible']:return None
 if name=='H_s11_n64':return OLD/'training/coverage_visible/final.pt'
 if name=='HV_s11_n64':return OLD/'training/coverage_both/final.pt'
 return OUT/'training'/name/'final.pt'

def reuse():
 p=bound();ids=p['development_ids'];sources={
  'g0':(rt.OUT,'g0'), 'fixed_visible':(REFERENCE,'fixed_visible'),
  'H_s11_n64':(REFERENCE,'meta_visible'), 'HV_s11_n64':(OLD,'coverage_both_final')}
 count={}
 for name,(base,alias) in sources.items():
  count[name]=0
  for ident in ids:
   q=base/'evaluation'/alias/(ident+'.json');pred=base/'predictions'/alias/ident/'body.npz'
   if not q.exists():continue
   r=read(q)
   if name=='g0':
    # Store the unmodified reference record and normalize its metric names only.
    r=dict(r);r['metrics']={k.removeprefix('full_'):v for k,v in (r.get('metrics') or {}).items() if k.startswith('full_')}
   else:
    assert r.get('labels_read') is False
    inf=read(base/'inference'/alias/(ident+'.json'))
    if inf.get('status')=='complete':
     assert inf['prediction']['input_sha']==read(rt.OUT/'inputs'/ident/'receipt.json')['episode_sha256']
     assert rt.sha(pred)==inf['prediction']['prediction_sha256']
     cfg=inf['prediction']['config'];assert cfg==read(rt.OUT/'protocol/online.json')
     cp=checkpoint(name)
     if cp:
      bind=inf['binding'];assert rt.sha(cp) in [bind.get('checkpoint_sha'),bind.get('checkpoint_sha256')]
    r['reuse_source_record_sha']=rt.sha(q)
   r['name']=name;r['reused_from']=str(q);r['plan_sha']=rt.sha(OUT/'plan.json')
   dest=OUT/'evaluation'/name/(ident+'.json')
   if dest.exists():assert read(dest)==r
   else:rt.write(dest,r)
   if pred.exists():
    target=OUT/'predictions'/name/ident/'body.npz';target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():os.link(pred,target)
    assert rt.sha(target)==rt.sha(pred)
   count[name]+=1
 rt.write(OUT/'reuse_receipt.json',dict(counts=count,plan_sha=rt.sha(OUT/'plan.json'),immutable_hardlinks=True));print(count,flush=True)

def infer(name,rank,workers):
 from gem_ttt_diagnosis import save_prediction
 p=bound();rt.precision();rt.verify_seal();a=old.Adapter(rt.config(),1.);cp=checkpoint(name)
 if cp:
  r=read(cp.with_suffix('.complete.json'));assert r['sha256']==rt.sha(cp)
  state=torch.load(cp,map_location='cpu',weights_only=False);a.basis=state['basis'].cuda()
 cfg=read(rt.OUT/'protocol/online.json');assert cfg['inner_clip'] is None
 binding=dict(plan_sha=rt.sha(OUT/'plan.json'),sources=p['source_hashes'],checkpoint_sha=rt.sha(cp) if cp else None,name=name)
 chosen=rt.rows('development')
 with forbid_labels():
  for row in chosen[rank::workers]:
   ident=row['job']['id'];dest=OUT/'inference'/name/(ident+'.json')
   if (OUT/'evaluation'/name/(ident+'.json')).exists():continue
   if dest.exists():
    rec=read(dest);assert rec['binding']==binding
    if rec['status']=='complete':assert rec['prediction']['prediction_sha256']==rt.sha(OUT/'predictions'/name/ident/'body.npz')
    continue
   ep,inp=rt.load_episode(row);common=dict(id=ident,source=row['job']['source_group'],binding=binding,labels_read=False,name=name)
   if ep is None:rt.write(dest,dict(**common,status='input_failure'));continue
   started=time.monotonic();failure=None;trace=[]
   try:
    if not ep['supports']:raise AdaptationFailure('No reliable support views; frozen fallback')
    w,trace=adapt_episode(a,ep,cfg)
    with torch.no_grad():pred=a.reconstruct(ep['final'],w)
    if not all(torch.isfinite(v).all() for v in pred['parameters'].values()):raise AdaptationFailure('Nonfinite prediction')
   except AdaptationFailure as exc:
    failure=str(exc)
    with torch.no_grad():pred=a.reconstruct(ep['final'],None)
   with np.load(rt.OUT/'predictions/g0'/ident/'body.npz') as z:
    root=z['root_world'].copy();delta=float(np.abs(pred['root_world'].cpu().numpy()-root).max());assert delta<=1e-6
   pred['root_world']=torch.from_numpy(root).to(pred['root_world'].device)
   result=save_prediction(OUT/'predictions'/name/ident,pred,ep,cfg,inp)
   rt.write(dest,dict(**common,status='complete',fallback=failure,trace=trace,prediction=result,
    seconds=time.monotonic()-started,root_serialization_roundoff_m=delta))
 a.close();rt.write(OUT/'workers'/f'infer_{name}_{rank}.json',dict(complete=True,binding=binding))

def evaluate(name,rank,workers):
 from motionttt.experiments.gem.offline import Geometry,Labels
 from motionttt.experiments.gem.evaluation import body_model
 from gem_ttt_diagnosis import score
 p=bound();rt.precision();g=Geometry();labels=Labels(g);body=body_model()
 for row in rt.rows('development')[rank::workers]:
  ident=row['job']['id'];dest=OUT/'evaluation'/name/(ident+'.json')
  if dest.exists():continue
  rec=read(OUT/'inference'/name/(ident+'.json'));assert rec['labels_read'] is False
  if rec['status']!='complete':rt.write(dest,rec);continue
  ep,_=rt.load_episode(row);lab=labels.load(row,ep,full=True);path=OUT/'predictions'/name/ident/'body.npz'
  assert rt.sha(path)==rec['prediction']['prediction_sha256']
  with np.load(path) as z:
   assert np.array_equal(z['frame_ids'],ep['frame_ids'].numpy())
   params={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
  with torch.no_grad():
   v=body(**params).vertices;T=ep['final']['T_camera_from_world'].cuda();v=torch.einsum('tnc,tcd->tnd',v-T[:,None,:3,3],T[:,:3,:3])
   rec['metrics']=score(dict(vertices_world=v),lab,g,ep,row)
  rec['labels_loaded_for_offline_evaluation']=True;rt.write(dest,rec)
 rt.write(OUT/'workers'/f'evaluate_{name}_{rank}.json',dict(complete=True,plan_sha=rt.sha(OUT/'plan.json')))

def summarize():
 p=bound();by={}
 for name in METHODS:
  records={i:read(OUT/'evaluation'/name/(i+'.json')) for i in p['development_ids']}
  by[name]=records
 common=[i for i in p['development_ids'] if all(all(by[n][i].get('metrics',{}).get(k) is not None and np.isfinite(by[n][i]['metrics'][k]) for k in METRICS) for n in METHODS)]
 groups={}
 for i in common:groups.setdefault(by['g0'][i]['source'],[]).append(i)
 results={};rng=np.random.default_rng(20261024)
 def contrast(a,b,key):
  gains=np.array([np.mean([by[b][i]['metrics'][key]-by[a][i]['metrics'][key] for i in ids]) for _,ids in sorted(groups.items())])
  boot=gains[rng.integers(len(gains),size=(10000,len(gains)))].mean(1)
  cases=np.array([by[b][i]['metrics'][key]-by[a][i]['metrics'][key] for i in common])
  return dict(gain_mm=float(gains.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),source_wins=int((gains>.001).sum()),sources=len(gains),condition_wins=int((cases>.001).sum()),
   conditions=len(cases),median_gain=float(np.median(cases)),by_source=dict(zip(sorted(groups),gains.tolist())))
 for name in METHODS:
  stats={}
  for k in METRICS:
   vals=[np.mean([by[name][i]['metrics'][k] for i in ids]) for ids in groups.values()]
   stats[k]=dict(mean=float(np.mean(vals)),vs_g0=contrast(name,'g0',k),vs_fixed=contrast(name,'fixed_visible',k))
  deg=np.array([by[name][i]['metrics']['pve_h_mm']-by['g0'][i]['metrics']['pve_h_mm'] for i in common])
  stats['tail']=dict(over5_count=int((deg>5).sum()),count=len(deg),p95=float(np.percentile(deg,95)),worst=float(deg.max()),worst_ids=[common[j] for j in np.argsort(-deg)[:2]])
  records=by[name];results[name]=dict(metrics=stats,status_counts={s:sum(r['status']==s for r in records.values()) for s in set(r['status'] for r in records.values())},
   fallback_count=sum(bool(r.get('fallback',r.get('fallback_reason'))) for r in records.values()),checkpoint_sha=rt.sha(checkpoint(name)) if checkpoint(name) else None)
 comparisons={}
 pairs=[(x.split(' vs ')[0],x.split(' vs ')[1]) for x in p['comparisons']]
 pairs += [('HV_s11_n64','H_s11_n64'),('H_s29_n64','H_s11_n64'),('HV_s29_n64','HV_s11_n64')]
 for a,b in pairs:comparisons[a+'_vs_'+b]={k:contrast(a,b,k) for k in METRICS}
 summary=dict(plan_sha=rt.sha(OUT/'plan.json'),results=results,comparisons=comparisons,
  common_conditions=len(common),sources=len(groups),total_conditions=len(p['development_ids']),observed_development=True,
  conditions_not_common=[i for i in p['development_ids'] if i not in common],primary_metric='source-equal full-mesh hidden PVE',
  budgets_not_pooled=True,intervals='10,000 source bootstrap; exploratory; no unseen generalization claim')
 rt.write(OUT/'summary.json',summary);print(json.dumps({n:dict(hidden=r['metrics']['pve_h_mm']['mean'],clear=r['metrics']['pve_clear_mm']['mean'],tail=r['metrics']['tail']) for n,r in results.items()}),flush=True)

if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('action',choices=['prepare','train','reuse','infer','evaluate','summarize']);q.add_argument('--name',choices=METHODS);q.add_argument('--rank',type=int,default=0);q.add_argument('--workers',type=int,default=8);a=q.parse_args()
 if a.action in ['prepare','reuse','summarize']:globals()[a.action]()
 elif a.action=='train':train(a.name)
 else:globals()[a.action](a.name,a.rank,a.workers)
