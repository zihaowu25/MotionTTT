"""Offline comparison at an observed sampler-output budget; never a meta optimizer."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
OUT=d.OUT/'matched_output_fp32'
def worker(rank,workers):
 p=d.binding();prov=d.provider();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;rows=[r for r in p['rows'] if r['job']['split']=='validation']
 for r in rows[rank::workers]:
  dest=OUT/'cases'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True);ep=d.load(r);c=d.cache_load(r);gt,valid,erased=d.labels(r,ep);pseudo=d.teacher(r);zero=DiffusionAdapter(prov);base=zero.generate(c['final'],zero.initial_weight())[0].centered_mesh;zero.close();berr=torch.linalg.vector_norm(base-gt,dim=-1)*1000;record={'job':r['job'],'baseline_erased_mm':float(berr[erased].mean()),'variants':{}}
  for loc,n in [('denoiser',16),('denoiser',96),('denoiser',192),('condition',96)]:
   a=DiffusionAdapter(prov,n,loc)
   for kind in ['2d','teacher3d','GT_S3D']:
    W=a.initial_weight();target=gt if kind=='GT_S3D' else pseudo;norm0=None
    for step in range(3):
     loss=d.recovery(a,c,ep,W,kind,target);g=torch.autograd.grad(loss,W)[0]
     if norm0 is None:norm0=g.norm().detach()
     W=(W-.01/3*g/norm0).detach().requires_grad_(True)
    pred,_=a.generate(c['final'],W);rms=float((pred.centered_mesh-base).square().sum(-1).mean().sqrt()*1000)
    for budget in [1.,5.]:
     low=0.;high=max(1.,2*budget/max(rms,1e-9));history=[]
     for _ in range(8):
      result,_=a.generate(c['final'],W*high);actual=float((result.centered_mesh-base).square().sum(-1).mean().sqrt()*1000)
      if actual>=budget:break
      high*=2
     assert actual>=budget,'Output budget not bracketed'
     for _ in range(20):
      scale=(low+high)/2;result,_=a.generate(c['final'],W*scale);actual=float((result.centered_mesh-base).square().sum(-1).mean().sqrt()*1000);history.append(actual)
      if abs(actual-budget)<.03*budget:break
      if actual<budget:low=scale
      else:high=scale
     k=f'{loc}_r{n}_{kind}_b{budget:g}';record['variants'][k]={'budget_mm':budget,'actual_rms_mm':actual,'matched':abs(actual-budget)<.03*budget,'scale':scale,'rms_history':history,'oracle':kind=='GT_S3D','metrics':d.metric(result,gt,valid,erased,base)}
     np.savez_compressed(dest/(k+'.npz'),centered_mesh=result.centered_mesh.cpu().numpy(),root_world=result.root_world.cpu().numpy())
   a.close()
  d.write(dest/'results.json',record);print(r['job']['id'],flush=True)
def summary():
 p=d.binding();rows=[json.loads((OUT/'cases'/r['job']['id']/'results.json').read_text()) for r in p['rows'] if r['job']['split']=='validation'];result={}
 for key in rows[0]['variants']:
  groups={};rms=[];unmatched=0
  for r in rows:
   v=r['variants'][key];groups.setdefault(r['job']['source_group'],[]).append(r['baseline_erased_mm']-v['metrics']['erased_pve_mm']);rms.append(v['actual_rms_mm']);unmatched+=not v['matched']
  values=np.array([np.mean(x) for x in groups.values()]);rng=np.random.default_rng(20261005);ci=np.quantile(rng.choice(values,(10000,len(values))).mean(1),[.025,.975]);result[key]={'gain_mm':float(values.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((values>0).sum()),'actual_mean_rms_mm':float(np.mean(rms)),'unmatched_conditions':unmatched}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['worker','summary']);parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=8);a=parser.parse_args();worker(a.rank,a.workers) if a.mode=='worker' else summary()
