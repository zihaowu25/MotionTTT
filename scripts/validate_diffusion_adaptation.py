"""Diffusion integration and matched adaptation diagnostics; formal test is excluded."""
from pathlib import Path
import argparse,json,sys,time,os,math,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.runtime import sha256_file
from diagnose_recovery_updates import write
OLD=ROOT/'assets/diagnostics/observation_adaptation_v2';OUT=ROOT/'assets/diagnostics/diffusion_adaptation_v1'
CFG=ROOT/'assets/runs/formal_recovery_v1/configs/meta.json'
def tree(x,device):
 if torch.is_tensor(x):return x.to(device)
 if isinstance(x,dict):return {k:tree(v,device) for k,v in x.items()}
 if isinstance(x,list):return [tree(v,device) for v in x]
 return x

def plan():
 from run_observation_adaptation import audit_gate
 audit_gate();rows=json.loads((OLD/'episode_index.json').read_text());OUT.mkdir(parents=True,exist_ok=True)
 variants=[{'location':loc,'rank':rank,'loss':loss,'strength':strength,'steps':3} for loc,rank in [('denoiser',16),('denoiser',96),('denoiser',192),('condition',96)] for loss in ['2d','teacher3d','GT_S3D'] for strength in [.01,.1]]
 p={'date':'2026-10-05','diagnostic_only':True,'formal_test_accessed':False,'source_files':{str(f.relative_to(ROOT)):sha256_file(f) for f in [ROOT/'motionttt/backbones/diffusion_adapter.py',Path(__file__)]},'input_index_sha256':sha256_file(OLD/'episode_index.json'),'config_sha256':sha256_file(CFG),'variants':variants,'replay_steps':[999,799,399],'sampler_steps':50,'guidance':'original unchanged [1,200,0]; zero initial noise; eta 0','root_protocol':'inherit same-input frozen trajectory after generation; raw root differences reported','normalization':'diagnostic fixed first-step gradient norm; total weight step strength over 3 updates; no GT norm used for deployable variants','init':'zero upward projection; seeded fixed orthonormal downward projection','rows':rows}
 write(OUT/'plan.json',p);print({'conditions':len(rows),'variants':len(variants)},flush=True)
def binding():
 p=json.loads((OUT/'plan.json').read_text())
 for f,h in p['source_files'].items():assert sha256_file(ROOT/f)==h
 assert sha256_file(OLD/'episode_index.json')==p['input_index_sha256'] and sha256_file(CFG)==p['config_sha256']
 return p

def provider():
 torch.set_num_threads(2);torch.manual_seed(20261005)
 return provider_from_config(json.loads(CFG.read_text()),ProjectPaths.load(),torch.device('cuda'))
def load(r):
 assert r['job']['split'] in ('train','validation') and sha256_file(r['path'])==r['sha256']
 ep,_=load_episode_bank(r['path'],'cuda',r['metadata']);assert ep.labels is None
 return ep

def prepare(rank,workers):
 p=binding();prov=provider();a=DiffusionAdapter(prov);fingerprint=prov.fingerprint();write(OUT/f'provider_{rank}.json',fingerprint)
 for r in p['rows'][rank::workers]:
  path=OUT/'cache'/(r['job']['id']+'.pt');receipt=path.with_suffix('.json')
  if receipt.exists():assert sha256_file(path)==json.loads(receipt.read_text())['sha256'];continue
  start=time.time();ep=load(r);caches={}
  for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000),('query',ep.query_task,r['job']['seed']+2000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]:
   cache=a.prepare(task,seed);error=float((cache['baseline_mesh']-task.proposal.mesh_world()).abs().max());assert error<1e-5,(name,error)
   caches[name]=tree(cache,'cpu')
  state={'contains_labels':False,'bank_sha256':r['sha256'],'provider':fingerprint,'caches':caches}
  path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial');torch.save(state,tmp);tmp.replace(path)
  write(receipt,{'sha256':sha256_file(path),'baseline_max_abs_m':error,'seconds':time.time()-start,'contains_labels':False})
  print({'case':r['job']['id'],'seconds':round(time.time()-start,2)},flush=True)
 write(OUT/f'prepare_{rank}.json',{'complete':True,'exit_verified_by_launcher':False});a.close()
def cache_load(r):
 path=OUT/'cache'/(r['job']['id']+'.pt');assert sha256_file(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
 # The verified local cache contains torch.__version__ as a TorchVersion subclass.
 torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
 state=torch.load(path,map_location='cuda',weights_only=True)
 assert state['contains_labels'] is False and state['bank_sha256']==r['sha256']
 return state['caches']
def labels(r,ep):
 row=r['job']['row'];assert sha256_file(row['labels'])==row['labels_sha256']
 obs=load_observation_bundle(row['observations']);lab=load_motion_labels(row['labels'],obs.frame_ids).to('cuda');gt=lab.mesh_world-lab.root_world[:,None];valid=lab.label_valid&ep.targets.frame_valid[:,None]
 uv,_,legal=project_world(lab.mesh_world,ep.targets);erased=points_in_raster(uv,load_mask(r['metadata']['deployment_mask_path']))&legal&valid
 return gt,valid,erased

def teacher(r):
 assert sha256_file(r['teacher_path'])==r['teacher_sha256']
 with np.load(r['teacher_path'],allow_pickle=False) as z:return torch.as_tensor(z['centered_mesh'].mean(0),device='cuda').detach()
def centered_frozen(c):
 roots=torch.einsum('n,tnc->tc',c['root_weights'],c['baseline_mesh']);return c['baseline_mesh']-roots[:,None]
def recovery(a,caches,ep,W,kind,target=None,full_chunk=False):
 losses=[]
 for i,s in enumerate(ep.support):
  c=caches[f'support_{i}'];roots=torch.einsum('n,tnc->tc',c['root_weights'],c['baseline_mesh'])
  for j in range(3):
   pred=a.replay(c,W,j);mask=s.target_mask&ep.targets.frame_valid[:,None]
   if kind=='2d':
    uv,_,legal=project_world(pred.centered_mesh+roots[:,None],ep.targets)
    # No model-dependent masking may silently hide newly invalid points.
    if bool((mask&~legal).any()):raise FloatingPointError('Illegal projected support point')
    residual=(uv-ep.targets.uv)/ep.targets.image_size[:,None,:]
   else:residual=pred.centered_mesh-target
   losses.append((torch.sqrt(residual.square().sum(-1)+1e-6)-.001)[mask].mean())
 return torch.stack(losses).mean()
def metric(pred,gt,valid,erased,base):
 err=torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)*1000
 return {'erased_pve_mm':float(err[erased].mean()),'all_pve_mm':float(err[valid].mean()),'rms_change_mm':float((pred.centered_mesh-base).square().sum(-1).mean().sqrt()*1000)}
def key(v):return f"{v['location']}_r{v['rank']}_{v['loss']}_s{v['strength']:g}"
def evaluate(rank,workers,split=None):
 p=binding();prov=provider();rows=[r for r in p['rows'] if split is None or r['job']['split']==split]
 for r in rows[rank::workers]:
  dest=OUT/'cases'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True)
  if (dest/'results.json').exists():continue
  start=time.time();ep=load(r);caches=cache_load(r);gt,valid,erased=labels(r,ep);pseudo=teacher(r);rec={'job':r['job'],'bank_sha256':r['sha256'],'test_accessed':False,'variants':{}}
  base=centered_frozen(caches['final']);berr=torch.linalg.vector_norm(base-gt,dim=-1)*1000;rec['baseline']={'erased_pve_mm':float(berr[erased].mean()),'all_pve_mm':float(berr[valid].mean())}
  np.savez_compressed(dest/'reference.npz',centered_mesh=base.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy(),root_world=torch.einsum('n,tnc->tc',caches['final']['root_weights'],caches['final']['baseline_mesh']).cpu().numpy())
  for loc,n in [('denoiser',16),('denoiser',96),('denoiser',192),('condition',96)]:
   a=DiffusionAdapter(prov,n,loc);W0=a.initial_weight();z,_=a.generate(caches['final'],W0);rec.setdefault('zero_errors',{})[f'{loc}_{n}']=float((z.centered_mesh-base).abs().max());assert rec['zero_errors'][f'{loc}_{n}']<1e-5
   for v in [v for v in p['variants'] if v['location']==loc and v['rank']==n]:
    W=a.initial_weight();target=gt if v['loss']=='GT_S3D' else pseudo;trace=[];norm0=None;cos=None;error=None;dt=time.time()
    try:
     for step in range(3):
      loss=recovery(a,caches,ep,W,v['loss'],target);g=torch.autograd.grad(loss,W)[0]
      assert bool(torch.isfinite(g).all()) and float(g.norm())>0
      if step==0:
       norm0=g.norm().detach();q=a.replay(caches['final'],W,0);oracle=(torch.sqrt((q.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[erased].mean();gh=torch.autograd.grad(oracle,W)[0];cos=float((g*gh).sum()/(g.norm()*gh.norm()).clamp_min(1e-20))
      W=(W-v['strength']/3*g/norm0).detach().requires_grad_(True);trace.append({'step':step+1,'loss':float(loss),'gradient_norm':float(g.norm()),'weight_norm':float(W.norm())})
     after=float(recovery(a,caches,ep,W,v['loss'],target));pred,rawroots=a.generate(caches['final'],W)
     assert bool(torch.isfinite(pred.mesh_world).all());roots=torch.einsum('n,tnc->tc',caches['final']['root_weights'],caches['final']['baseline_mesh']);rawchange=float(torch.linalg.vector_norm(rawroots-roots,dim=-1).max()*1000)
     metrics=metric(pred,gt,valid,erased,base);np.savez_compressed(dest/(key(v)+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
    except (FloatingPointError,AssertionError) as exc:after=None;metrics=None;rawchange=None;error=str(exc)
    rec['variants'][key(v)]={'config':v,'oracle':v['loss']=='GT_S3D','initial_gradient_cosine_hidden3d':cos,'trace':trace,'loss_after':after,'metrics':metrics,'raw_max_root_change_mm':rawchange,'failure':error,'seconds':time.time()-dt}
   a.close()
  rec['seconds']=time.time()-start;rec['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/2**30;write(dest/'results.json',rec);print({'case':r['job']['id'],'seconds':round(rec['seconds'],2)},flush=True)
 write(OUT/f'evaluate_{split}_{rank}.json',{'complete':True})
def summarize():
 p=binding();records=[json.loads((OUT/'cases'/r['job']['id']/'results.json').read_text()) for r in p['rows']];out={}
 for split in ['train','validation']:
  rows=[r for r in records if r['job']['split']==split];out[split]={}
  for v in p['variants']:
   k=key(v);g={};cos=[];rms=[];fail=0
   for r in rows:
    z=r['variants'][k]
    if z['failure']:fail+=1;continue
    g.setdefault(r['job']['source_group'],[]).append(r['baseline']['erased_pve_mm']-z['metrics']['erased_pve_mm']);cos.append(z['initial_gradient_cosine_hidden3d']);rms.append(z['metrics']['rms_change_mm'])
   group=np.array([np.mean(x) for x in g.values()]);rng=np.random.default_rng(20261005);boot=np.mean(rng.choice(group,(10000,len(group))),axis=1)
   out[split][k]={'gain_mm':float(group.mean()),'source_bootstrap95_mm':np.quantile(boot,[.025,.975]).tolist(),'positive_sources':int((group>0).sum()),'sources':len(group),'median_gradient_cosine':float(np.median(cos)),'rms_change_mm':float(np.mean(rms)),'failures':fail,'source_gains':{s:float(np.mean(x)) for s,x in g.items()}}
 write(OUT/'summary.json',out);print(json.dumps(out['validation'],indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','prepare','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--split');a=p.parse_args()
 {'plan':plan,'prepare':lambda:prepare(a.rank,a.workers),'evaluate':lambda:evaluate(a.rank,a.workers,a.split),'summary':summarize}[a.mode]()
