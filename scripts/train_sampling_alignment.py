"""Controlled full-sampler outer objective and learned support-projection probe."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
from train_diffusion_pilot import chunk_recovery
OUT=d.OUT/'sampling_alignment'
def make_plan():
 previous=json.loads((d.OUT/'training/2d/config.json').read_text());d.write(OUT/'config.json',{'steps':64,'seeds':[11,29,47],'modes':['init_static','init_meta','projection_static','projection_meta'],'init_lr':3e-6,'projection_lr':3e-4,'inner_lr':previous['inner_lr'],'inner_steps':3,'rank':96,'fast_parameters':49152,'projection_parameters':49152,'init':'zero upward projection; shared deterministic orthonormal downward projection','inner':'single masked 2D recovery on physically masked support states','outer':'single actual-erased 3D recovery after differentiable guided 50-step DDIM; original guidance-internal explicit detaches retained','sampler_gradient':'full autograd including guidance Hessian, not detached guidance correction','precision':'FP32 optimization; original TF32 shared final evaluation sampler','formal_test_accessed':False,'source_files':{str(f.relative_to(ROOT)):d.sha256_file(f) for f in [Path(__file__),ROOT/'scripts/train_diffusion_pilot.py',ROOT/'motionttt/backbones/differentiable_ddim.py',ROOT/'motionttt/backbones/diffusion_chunks.py']}})
def config():
 c=json.loads((OUT/'config.json').read_text());assert all(d.sha256_file(ROOT/f)==h for f,h in c['source_files'].items());return c

def adapt(a,c,ep,W,cfg,meta):
 for _ in range(cfg['inner_steps']):
  loss=chunk_recovery(a,c,ep,W,'2d',None);g=torch.autograd.grad(loss,W,create_graph=meta)[0];W=W-cfg['inner_lr']*g
  if not meta:W=W.detach().requires_grad_(True)
 return W

def train(seed,mode):
 cfg=config();p=d.binding();prov=d.provider();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;a=DiffusionAdapter(prov,96,'denoiser');learn_projection=mode.startswith('projection');a.basis=torch.nn.Parameter(a.basis.clone(),requires_grad=learn_projection);W=torch.nn.Parameter(a.initial_weight().detach());groups=[{'params':[W],'lr':cfg['init_lr']}]
 if learn_projection:groups.append({'params':[a.basis],'lr':cfg['projection_lr']})
 optimizer=torch.optim.Adam(groups);rows=[r for r in p['rows'] if r['job']['split']=='train'];resident=[]
 for r in rows:
  ep=d.load(r);c=d.cache_load(r);gt,valid,erased=d.labels(r,ep);resident.append((ep,c,gt,erased))
 order=np.random.default_rng(seed).integers(len(rows),size=cfg['steps']);trace=[];start=time.time();initial_basis=a.basis.detach().clone();frozen={k:v.detach().clone() for k,v in prov.model.ws_model.named_parameters()}
 for step,index in enumerate(order):
  ep,c,gt,mask=resident[index];fast=W.clone()
  if mode.endswith('meta'):fast=adapt(a,c,ep,fast,cfg,True)
  sample=differentiable_sample(a,c['final'],fast);pred=a.decode(sample,c['final']['batch'],c['final']['root_weights'],True);loss=(torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean();optimizer.zero_grad(set_to_none=True);loss.backward();assert W.grad is not None and bool(torch.isfinite(W.grad).all());assert not learn_projection or (a.basis.grad is not None and bool(torch.isfinite(a.basis.grad).all()));torch.nn.utils.clip_grad_norm_([W,a.basis] if learn_projection else [W],1.);optimizer.step();trace.append({'step':step+1,'loss_m':float(loss),'weight_norm':float(W.norm()),'basis_relative_change':float((a.basis-initial_basis).norm()/initial_basis.norm())})
  if (step+1)%8==0:print({'seed':seed,'mode':mode,**trace[-1]},flush=True)
 assert all(torch.equal(v,frozen[k]) for k,v in prov.model.ws_model.named_parameters());dest=OUT/f'seed_{seed}_{mode}';dest.mkdir(parents=True,exist_ok=True);torch.save({'weight':W.detach().cpu(),'basis':a.basis.detach().cpu(),'seed':seed,'mode':mode,'config':cfg,'step':cfg['steps']},dest/'checkpoint.pt');d.write(dest/'training.json',{'complete':True,'seconds':time.time()-start,'trace':trace,'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'checkpoint_sha256':d.sha256_file(dest/'checkpoint.pt'),'frozen_backbone_unchanged':True});a.close()
def evaluate(rank,workers):
 cfg=config();p=d.binding();prov=d.provider();a=DiffusionAdapter(prov,96,'denoiser');weights={(seed,mode):torch.load(OUT/f'seed_{seed}_{mode}/checkpoint.pt',map_location='cuda',weights_only=True) for seed in cfg['seeds'] for mode in cfg['modes']};rows=[r for r in p['rows'] if r['job']['split']=='validation']
 for r in rows[rank::workers]:
  ep=d.load(r);c=d.cache_load(r);gt,valid,erased=d.labels(r,ep);base=d.centered_frozen(c['final']);record={'job':r['job'],'baseline_erased_mm':float(torch.linalg.vector_norm(base-gt,dim=-1)[erased].mean()*1000),'variants':{}};dest=OUT/'evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True)
  for (seed,mode),ckpt in weights.items():
   a.basis=ckpt['basis']
   for ttt in [False,True]:
    W=ckpt['weight'].detach().clone().requires_grad_(True);torch.backends.cuda.matmul.allow_tf32=False
    if ttt:W=adapt(a,c,ep,W,cfg,False)
    torch.backends.cuda.matmul.allow_tf32=True;pred,raw=a.generate(c['final'],W);assert bool(torch.isfinite(pred.mesh_world).all());name=f'{seed}_{mode}_'+('ttt' if ttt else 'static');record['variants'][name]=d.metric(pred,gt,valid,erased,base);np.savez_compressed(dest/(name+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  d.write(dest/'results.json',record);print(r['job']['id'],flush=True)
 a.close()
def summary():
 cfg=config();p=d.binding();rows=[json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text()) for r in p['rows'] if r['job']['split']=='validation'];result={}
 for mode in cfg['modes']:
  for suffix in ['static','ttt']:
   groups={};values=[]
   for r in rows:
    es=[r['variants'][f'{s}_{mode}_{suffix}']['erased_pve_mm'] for s in cfg['seeds']];values.extend(es);gain=r['baseline_erased_mm']-np.mean(es) if suffix=='static' else np.mean([r['variants'][f'{s}_{mode}_static']['erased_pve_mm']-r['variants'][f'{s}_{mode}_ttt']['erased_pve_mm'] for s in cfg['seeds']]);groups.setdefault(r['job']['source_group'],[]).append(gain)
   means=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261005);ci=np.quantile(rng.choice(means,(10000,len(means))).mean(1),[.025,.975]);result[mode+'_'+suffix]={'pve_mm':float(np.mean(values)),'gain_mm':float(means.mean()),'gain_reference':'frozen' if suffix=='static' else 'same-seed same-mode static','source_bootstrap95_mm':ci.tolist(),'positive_sources':int((means>0).sum()),'seed_means_mm':{str(s):float(np.mean([r['variants'][f'{s}_{mode}_{suffix}']['erased_pve_mm'] for r in rows])) for s in cfg['seeds']}}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','train','evaluate','summary']);p.add_argument('--seed',type=int,default=11);p.add_argument('--variant',default='init_meta');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();{'plan':make_plan,'train':lambda:train(a.seed,a.variant),'evaluate':lambda:evaluate(a.rank,a.workers),'summary':summary}[a.mode]()
