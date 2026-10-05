"""Matched tiny initialization-training experiment, not a formal benchmark run."""
from pathlib import Path
import argparse,json,sys,time,copy,os
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.diffusion_chunks import replay_chunk
OUT=d.OUT/'training'

def choose(kind):
 summary=json.loads((d.OUT/'summary.json').read_text());plan=d.binding();eligible=[v for v in plan['variants'] if v['loss']==kind and v['location']=='denoiser' and v['rank']==96]
 # Only training outcomes select a candidate. Validation is not accessed here.
 chosen=max(eligible,key=lambda v:summary['train'][d.key(v)]['gain_mm'])
 records=[json.loads((d.OUT/'cases'/r['job']['id']/'results.json').read_text()) for r in plan['rows'] if r['job']['split']=='train']
 norms=[r['variants'][d.key(chosen)]['trace'][0]['gradient_norm'] for r in records if r['variants'][d.key(chosen)]['failure'] is None]
 config={'chosen':chosen,'selection':'architecture fixed to denoiser rank96 (49152 weights); strength from training source mean only. Exploratory comparison, not a new untouched validation claim','inner_lr':chosen['strength']/chosen['steps']/float(np.median(norms)),'warm_steps':64,'continuation_steps':64,'outer_lr':3e-5,'precision':'FP32 replay training/updates, original upstream TF32 final sampler shared by static/TTT/baseline','seeds':[11,29,47],'outer_target':'single 3D motion recovery on label-valid final-task region; frozen replay trajectory','inner_target':'single chosen support recovery; only observed 2D or frozen teacher','meta_gradient':'full second order through three SGD updates and all replay denoiser forwards; no gradient through frozen trajectory construction or original guidance/sampling','source_files':{str(Path(__file__).relative_to(ROOT)):d.sha256_file(__file__),'motionttt/backbones/diffusion_chunks.py':d.sha256_file(ROOT/'motionttt/backbones/diffusion_chunks.py')},'diagnostic_only':True}
 d.write(OUT/'config.json',config);print(config,flush=True)
def outer(a,c,W,gt,valid):
 return torch.stack([(torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[valid].mean() for pred in replay_chunk(a,[c],W)]).mean()
def chunk_recovery(a,caches,ep,W,kind,target):
 predictions=replay_chunk(a,[caches[f'support_{i}'] for i in range(len(ep.support))],W);losses=[]
 for i,s in enumerate(ep.support):
  c=caches[f'support_{i}'];roots=torch.einsum('n,tnc->tc',c['root_weights'],c['baseline_mesh']);mask=s.target_mask&ep.targets.frame_valid[:,None]
  for pred in predictions[i*3:(i+1)*3]:
   if kind=='2d':
    uv,_,legal=d.project_world(pred.centered_mesh+roots[:,None],ep.targets)
    if bool((mask&~legal).any()):raise FloatingPointError('Illegal projected support point')
    residual=(uv-ep.targets.uv)/ep.targets.image_size[:,None,:]
   else:residual=pred.centered_mesh-target
   losses.append((torch.sqrt(residual.square().sum(-1)+1e-6)-.001)[mask].mean())
 return torch.stack(losses).mean()
def update(a,caches,ep,W,config,pseudo,meta):
 for _ in range(config['chosen']['steps']):
  loss=chunk_recovery(a,caches,ep,W,config['chosen']['loss'],pseudo)
  g=torch.autograd.grad(loss,W,create_graph=meta)[0];W=W-config['inner_lr']*g
  if not meta:W=W.detach().requires_grad_(True)
 return W

def train(seed,mode):
 config=json.loads((OUT/'config.json').read_text());assert all(d.sha256_file(ROOT/f)==h for f,h in config['source_files'].items());p=d.binding();prov=d.provider();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;v=config['chosen'];a=DiffusionAdapter(prov,v['rank'],v['location']);torch.manual_seed(seed);W=torch.nn.Parameter(a.initial_weight().detach());optimizer=torch.optim.Adam([W],lr=config['outer_lr']);rows=[r for r in p['rows'] if r['job']['split']=='train'];rng=np.random.default_rng(seed);order=rng.integers(len(rows),size=128).tolist();trace=[];start=time.time();out=OUT/f'seed_{seed}_{mode}';out.mkdir(parents=True,exist_ok=True)
 before={k:v.detach().clone() for k,v in prov.model.ws_model.named_parameters()}
 for step in range(128):
  r=rows[order[step]];ep=d.load(r);c=d.cache_load(r);gt,valid,erased=d.labels(r,ep);pseudo=d.teacher(r);fast=W.clone();is_meta=mode=='meta' and step>=64
  if is_meta:fast=update(a,c,ep,fast,config,pseudo,True)
  loss=outer(a,c['final'],fast,gt,valid);optimizer.zero_grad(set_to_none=True);loss.backward();assert W.grad is not None and bool(torch.isfinite(W.grad).all());gn=float(W.grad.norm());torch.nn.utils.clip_grad_norm_([W],1.);optimizer.step();assert bool(torch.isfinite(W).all());trace.append({'step':step+1,'loss_m':float(loss),'gradient_norm':gn,'weight_norm':float(W.norm()),'phase':'meta' if is_meta else 'supervised'})
  if (step+1)%16==0:print({'seed':seed,'mode':mode,**trace[-1]},flush=True)
  if step==63:torch.save({'weight':W.detach().cpu(),'step':64,'config':config,'seed':seed},out/'warm_checkpoint.pt')
 assert all(torch.equal(v,before[k]) for k,v in prov.model.ws_model.named_parameters()),'Frozen denoiser changed'
 torch.save({'weight':W.detach().cpu(),'step':128,'config':config,'seed':seed,'mode':mode},out/'checkpoint.pt');d.write(out/'train.json',{'complete':True,'trace':trace,'seconds':time.time()-start,'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'checkpoint_sha256':d.sha256_file(out/'checkpoint.pt'),'frozen_backbone_unchanged':True,'formal_test_accessed':False});a.close()
def evaluate(rank,workers):
 config=json.loads((OUT/'config.json').read_text());p=d.binding();prov=d.provider();v=config['chosen'];a=DiffusionAdapter(prov,v['rank'],v['location']);rows=[r for r in p['rows'] if r['job']['split']=='validation'];weights={(seed,mode):torch.load(OUT/f'seed_{seed}_{mode}/checkpoint.pt',map_location='cuda',weights_only=True)['weight'] for seed in config['seeds'] for mode in ['warm','meta']}
 for r in rows[rank::workers]:
  dest=OUT/'evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True);ep=d.load(r);c=d.cache_load(r);gt,valid,erased=d.labels(r,ep);pseudo=d.teacher(r);base=d.centered_frozen(c['final']);result={'job':r['job'],'baseline_erased_mm':float(torch.linalg.vector_norm(base-gt,dim=-1)[erased].mean()*1000),'variants':{}}
  for (seed,mode),initial in weights.items():
   for adapt in [False,True]:
    W=initial.detach().clone().requires_grad_(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if adapt:W=update(a,c,ep,W,config,pseudo,False)
    torch.backends.cuda.matmul.allow_tf32=True
    pred,raw=a.generate(c['final'],W);assert bool(torch.isfinite(pred.mesh_world).all());name=f'{seed}_{mode}_'+('ttt' if adapt else 'static');result['variants'][name]=d.metric(pred,gt,valid,erased,base);np.savez_compressed(dest/(name+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  d.write(dest/'results.json',result);print({'case':r['job']['id']},flush=True)
 a.close()
def summarize():
 p=d.binding();cfg=json.loads((OUT/'config.json').read_text());rows=[json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text()) for r in p['rows'] if r['job']['split']=='validation'];summary={}
 for mode in ['warm','meta']:
  for adapt in ['static','ttt']:
   gs={};raw=[]
   for r in rows:
    errors=[r['variants'][f'{s}_{mode}_{adapt}']['erased_pve_mm'] for s in cfg['seeds']];raw.extend(errors);g=(r['baseline_erased_mm']-np.mean(errors)) if adapt=='static' else np.mean([r['variants'][f'{s}_{mode}_static']['erased_pve_mm']-r['variants'][f'{s}_{mode}_ttt']['erased_pve_mm'] for s in cfg['seeds']]);gs.setdefault(r['job']['source_group'],[]).append(g)
   group=np.array([np.mean(x) for x in gs.values()]);rng=np.random.default_rng(20261005);ci=np.quantile(rng.choice(group,(10000,len(group))).mean(1),[.025,.975]);summary[mode+'_'+adapt]={'pve_mm':float(np.mean(raw)),'gain_mm':float(group.mean()),'gain_reference':'frozen baseline' if adapt=='static' else 'same seed and mode static','source_bootstrap95_mm':ci.tolist(),'positive_sources':int((group>0).sum()),'seed_means_mm':{str(s):float(np.mean([r['variants'][f'{s}_{mode}_{adapt}']['erased_pve_mm'] for r in rows])) for s in cfg['seeds']},'sources':len(group)}
 d.write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['choose','train','evaluate','summary']);p.add_argument('--loss',choices=['2d','teacher3d'],default='teacher3d');p.add_argument('--seed',type=int,default=11);p.add_argument('--training-mode',choices=['warm','meta'],default='meta');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);args=p.parse_args();OUT=OUT/args.loss;{'choose':lambda:choose(args.loss),'train':lambda:train(args.seed,args.training_mode),'evaluate':lambda:evaluate(args.rank,args.workers),'summary':summarize}[args.mode]()
