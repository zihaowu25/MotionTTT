"""After-failure simplification: train only the update subspace; zero fast init."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
import train_sampling_alignment as t
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=d.OUT/'zero_init_projection'
def plan():
 cfg=t.config();d.write(OUT/'config.json',{'steps':64,'seeds':[11,29,47],'slow_parameters':49152,'fast_parameters':49152,'projection_lr':3e-4,'inner_lr':cfg['inner_lr'],'inner_steps':3,'rank':96,'fast_initialization':'fixed exact zero; never trained','outer':'same actual-erased PVE after graph-preserving full50 sampler','source_files':{str(Path(__file__).relative_to(ROOT)):d.sha256_file(__file__)},'exploratory_after_new_source_failure':True,'datasets':'same 8 train,8 old validation,5 reused new validation; not untouched evaluation','train_plan_sha256':d.sha256_file(d.OUT/'plan.json'),'predecessor_config_sha256':d.sha256_file(t.OUT/'config.json')})
def config():
 cfg=json.loads((OUT/'config.json').read_text());assert all(d.sha256_file(ROOT/f)==h for f,h in cfg['source_files'].items());return cfg
def train(seed):
 cfg=config();rows=[r for r in d.binding()['rows'] if r['job']['split']=='train'];prov=d.provider();a=DiffusionAdapter(prov);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;a.basis=torch.nn.Parameter(a.basis.clone());opt=torch.optim.Adam([a.basis],lr=cfg['projection_lr']);resident=[]
 for r in rows:
  ep=d.load(r);c=d.cache_load(r);gt,valid,erased=d.labels(r,ep);resident.append((ep,c,gt,erased))
 order=np.random.default_rng(seed).integers(len(rows),size=cfg['steps']);trace=[];frozen={k:v.clone() for k,v in prov.model.ws_model.named_parameters()};start=time.time()
 for step,i in enumerate(order):
  ep,c,gt,erased=resident[i];fast=t.adapt(a,c,ep,a.initial_weight(),cfg,True);sample=differentiable_sample(a,c['final'],fast);pred=a.decode(sample,c['final']['batch'],c['final']['root_weights'],True);loss=(torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[erased].mean();opt.zero_grad(set_to_none=True);loss.backward();assert bool(torch.isfinite(a.basis.grad).all());torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step();trace.append({'step':step+1,'loss_m':float(loss),'projection_norm':float(a.basis.norm())})
  if (step+1)%16==0:print(seed,trace[-1],flush=True)
 assert all(torch.equal(v,frozen[k]) for k,v in prov.model.ws_model.named_parameters());dest=OUT/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True);torch.save({'basis':a.basis.detach().cpu(),'seed':seed,'step':64,'config':cfg},dest/'checkpoint.pt');d.write(dest/'training.json',{'trace':trace,'seconds':time.time()-start,'frozen_unchanged':True,'checkpoint_sha256':d.sha256_file(dest/'checkpoint.pt')});a.close()
def evaluate(rank,workers):
 cfg=config();rows=[('old',r) for r in d.binding()['rows'] if r['job']['split']=='validation']+[('new_reused',r) for r in json.loads((ROOT/'assets/diagnostics/diffusion_holdout_v1/episode_index.json').read_text())];prov=d.provider();a=DiffusionAdapter(prov);weights={s:torch.load(OUT/f'seed_{s}/checkpoint.pt',map_location='cuda',weights_only=True)['basis'] for s in cfg['seeds']};torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 for split,r in rows[rank::workers]:
  ep=d.load(r)
  if split=='old':c=d.cache_load(r)
  else:c={name:a.prepare(task,seed) for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]}
  base=a.generate(c['final'],a.initial_weight())[0];predictions={}
  for seed,basis in weights.items():
   a.basis=basis;static=a.generate(c['final'],a.initial_weight())[0];assert torch.equal(static.centered_mesh,base.centered_mesh),'Nonzero static correction';fast=t.adapt(a,c,ep,a.initial_weight(),cfg,False);predictions[str(seed)]=a.generate(c['final'],fast)[0]
  gt,valid,erased=d.labels(r,ep);rec={'job':r['job'],'split':split,'base':d.metric(base,gt,valid,erased,base.centered_mesh),'variants':{k:d.metric(pred,gt,valid,erased,base.centered_mesh) for k,pred in predictions.items()},'static_max_abs_error':0.,'labels_used_for_updates':False};dest=OUT/'evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True)
  for k,pred in predictions.items():np.savez_compressed(dest/(k+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  d.write(dest/'results.json',rec);print(split,r['job']['id'],flush=True)
 a.close()
def summary():
 cfg=config();rows=[json.loads(f.read_text()) for f in (OUT/'evaluation').glob('*/results.json')];assert len(rows)==42;result={}
 for split in ['old','new_reused']:
  sub=[r for r in rows if r['split']==split];g={}
  for r in sub:g.setdefault(r['job']['source_group'],[]).append(r['base']['erased_pve_mm']-np.mean([r['variants'][str(s)]['erased_pve_mm'] for s in cfg['seeds']]))
  a=np.array([np.mean(v) for v in g.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(a,(10000,len(a))).mean(1),[.025,.975]);result[split]={'gain_mm':float(a.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((a>0).sum()),'sources':len(a),'pve_mm':float(np.mean([r['variants'][str(s)]['erased_pve_mm'] for r in sub for s in cfg['seeds']])),'baseline_pve_mm':float(np.mean([r['base']['erased_pve_mm'] for r in sub]))}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','train','evaluate','summary']);p.add_argument('--seed',type=int,default=11);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=5);args=p.parse_args();{'plan':plan,'train':lambda:train(args.seed),'evaluate':lambda:evaluate(args.rank,args.workers),'summary':summary}[args.mode]()
