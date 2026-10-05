"""Provisional old-pool curves on already visually approved development inputs."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
import train_sampling_alignment as t
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
OUT=c.OUT/'provisional_old_controls'
def worker(rank,workers):
 cfg=c.config();c.review_gate('old8');review=ROOT/'assets/diagnostics/diffusion_holdout_v1/visual_audit/review.json';assert json.loads(review.read_text())['approved'];rs=[r for r in json.loads((c.OUT/'preparation_plan.json').read_text())['reused'] if r['job']['split']=='validation'];prov=d.provider();a=DiffusionAdapter(prov);weights={}
 for seed in cfg['seeds']:
  for budget in [64,256]:
   f=c.OUT/'training'/f'old8_seed_{seed}'/f'step_{budget:04d}.pt';assert d.sha256_file(f)==json.loads(f.with_suffix('.json').read_text())['sha256'];weights[f'old8_{seed}_{budget}']=torch.load(f,map_location='cuda',weights_only=True)['basis']
 for r in rs[rank::workers]:
  ep=d.load(r);path=c.cache_path(r)
  if not path.exists():
   torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;cache={name:a.prepare(task,seed) for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]};path.parent.mkdir(parents=True,exist_ok=True);torch.save({'contains_labels':False,'bank_sha256':r['sha256'],'caches':d.tree(cache,'cpu')},path);d.write(path.with_suffix('.json'),{'sha256':d.sha256_file(path),'contains_labels':False,'prepared_from_previously_visually_approved_input':True})
  cache=c.load_cache(r);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;base=a.generate(cache['final'],a.initial_weight())[0];gt,valid,erased=d.labels(r,ep);visible=ep.O&valid
  def metric(pred):
   m=d.metric(pred,gt,valid,erased,base.centered_mesh);m['visible_pve_mm']=float(torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[visible].mean()*1000);return m
  rec={'job':r['job'],'baseline':metric(base),'variants':{},'new_input_review_required_before_main_evaluation':True};dest=OUT/r['job']['id'];dest.mkdir(parents=True,exist_ok=True)
  for name,basis in [('untrained',c.initial_basis(a)),*weights.items()]:
   a.basis=basis;W=t.adapt(a,cache,ep,a.initial_weight(),cfg,False);pred,_=a.generate(cache['final'],W);rec['variants'][name]=metric(pred);np.savez_compressed(dest/(name+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  d.write(dest/'results.json',rec);print('control evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 cfg=c.config();rs=[json.loads(f.read_text()) for f in OUT.glob('*/results.json')];assert len(rs)==42;result={}
 for pool,budget in [('untrained',0),('old8',64),('old8',256)]:
  group={};vis={}
  for r in rs:
   keys=['untrained'] if pool=='untrained' else [f'old8_{s}_{budget}' for s in cfg['seeds']];g=r['baseline']['erased_pve_mm']-np.mean([r['variants'][k]['erased_pve_mm'] for k in keys]);group.setdefault(r['job']['source_group'],[]).append(g);vis.setdefault(r['job']['source_group'],[]).append(r['baseline']['visible_pve_mm']-np.mean([r['variants'][k]['visible_pve_mm'] for k in keys]))
  values=np.array([np.mean(v) for v in group.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(values,(10000,len(values))).mean(1),[.025,.975]);result[f'{pool}_{budget}']={'gain_mm':float(values.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((values>0).sum()),'sources':len(group),'visible_gain_mm':float(np.mean([np.mean(v) for v in vis.values()])),'source_gains':{g:float(np.mean(v)) for g,v in group.items()}}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=2);a=p.parse_args();worker(a.rank,a.workers) if a.mode=='worker' else summary()
