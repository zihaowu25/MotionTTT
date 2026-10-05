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
def config():
 cfg=json.loads((OUT/'config.json').read_text());assert all(d.sha256_file(ROOT/f)==h for f,h in cfg['source_files'].items());return cfg
def evaluate(rank,workers):
 cfg=config();rows=[('new_reused',r) for r in json.loads((ROOT/'assets/diagnostics/diffusion_holdout_v1/episode_index.json').read_text())];prov=d.provider();a=DiffusionAdapter(prov);weights={s:torch.load(OUT/f'seed_{s}/checkpoint.pt',map_location='cuda',weights_only=True)['basis'] for s in cfg['seeds']};torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 for split,r in rows[rank::workers]:
  ep=d.load(r)
  if split=='old':c=d.cache_load(r)
  else:
   torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
   c={name:a.prepare(task,seed) for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]}
   torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  base=a.generate(c['final'],a.initial_weight())[0];predictions={}
  for seed,basis in weights.items():
   a.basis=basis;static=a.generate(c['final'],a.initial_weight())[0];assert torch.equal(static.centered_mesh,base.centered_mesh),'Nonzero static correction';fast=t.adapt(a,c,ep,a.initial_weight(),cfg,False);predictions[str(seed)]=a.generate(c['final'],fast)[0]
  gt,valid,erased=d.labels(r,ep);rec={'job':r['job'],'split':split,'base':d.metric(base,gt,valid,erased,base.centered_mesh),'variants':{k:d.metric(pred,gt,valid,erased,base.centered_mesh) for k,pred in predictions.items()},'static_max_abs_error':0.,'labels_used_for_updates':False};dest=OUT/'matched_new_evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True)
  for k,pred in predictions.items():np.savez_compressed(dest/(k+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  d.write(dest/'results.json',rec);print(split,r['job']['id'],flush=True)
 a.close()
def summary():
 cfg=config();rows=[json.loads(f.read_text()) for f in (OUT/'matched_new_evaluation').glob('*/results.json')];assert len(rows)==10;groups={}
 for r in rows:groups.setdefault(r['job']['source_group'],[]).append(r['base']['erased_pve_mm']-np.mean([r['variants'][str(seed)]['erased_pve_mm'] for seed in cfg['seeds']]))
 gains=np.array([np.mean(v) for v in groups.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(gains,(10000,len(gains))).mean(1),[.025,.975]);result={'pve_mm':float(np.mean([r['variants'][str(seed)]['erased_pve_mm'] for r in rows for seed in cfg['seeds']])),'baseline_pve_mm':float(np.mean([r['base']['erased_pve_mm'] for r in rows])),'gain_mm':float(gains.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((gains>0).sum()),'conditions':len(rows),'static_equal_baseline':all(r['static_max_abs_error']==0 for r in rows),'exploratory_reused_validation':True,'precision':'original TF32 lifting, FP32 adaptation/final sampling; matched to sealed new-source protocol'}
 d.write(OUT/'matched_new_summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['evaluate','summary']);p.add_argument('--seed',type=int,default=11);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=5);args=p.parse_args();{'evaluate':lambda:evaluate(args.rank,args.workers),'summary':summary}[args.mode]()
