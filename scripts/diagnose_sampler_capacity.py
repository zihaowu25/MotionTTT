"""Explicitly non-deployable 3D direction controls for the complete sampler."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import diagnose_sampler_support as f
import validate_sampler_transfer as v
import run_transfer_recovery,run_transfer_coverage as c
import validate_diffusion_adaptation as d
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=ROOT/'assets/diagnostics/sampler_capacity_v8'
DOC=ROOT/'skills/plan/041_20261005_sampler_capacity_protocol.md'
def rows():
 groups={}
 for r in v.rows():groups.setdefault(r['job']['source_group'],[]).append(r)
 return [min(rr,key=lambda r:d.hashlib.sha256(r['job']['id'].encode()).hexdigest()) for g,rr in sorted(groups.items())]
def plan():
 v.gate();OUT.mkdir(parents=True,exist_ok=True);d.write(OUT/'plan.json',{'parent_plan_sha256':d.sha256_file(v.OUT/'plan.json'),'source_sha256':d.sha256_file(__file__),'document_sha256':d.sha256_file(DOC),'condition_ids':[r['job']['id'] for r in rows()],'seed':11,'fast_init':'zero','inner_steps':3,'norm_match':'each oracle step gradient rescaled to full2D gradient norm at same oracle W; identical frozen full LR','GT_used_for_diagnostic_updates':True,'deployable':False,'formal_test_accessed':False})
def gate():
 v.gate();p=json.loads((OUT/'plan.json').read_text());assert p['parent_plan_sha256']==d.sha256_file(v.OUT/'plan.json') and p['source_sha256']==d.sha256_file(__file__) and p['document_sha256']==d.sha256_file(DOC);assert p['condition_ids']==[r['job']['id'] for r in rows()];return p
def loss3d(a,cache,ep,W,gt,valid,erased,kind):
 ls=[]
 keys=['final'] if kind=='GT_D' else ['support_0','support_1']
 for i,key in enumerate(keys):
  cc=cache[key];z=differentiable_sample(a,cc,W);pred=a.decode(z,cc['batch'],cc['root_weights'],True);mask=erased if kind=='GT_D' else ep.support[i].target_mask&valid;assert bool(mask.any());ls.append((torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean())
 return torch.stack(ls).mean()
def evaluate(rank,workers):
 gate();a=f.setup();a.basis=f.weights(a)['11'];lr=json.loads((f.OUT/'calibration.json').read_text())['seeds']['11']['full_lr']
 for r in rows()[rank::workers]:
  folder=OUT/'evaluation'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);path=folder/'results.json'
  if path.exists():assert len(json.loads(path.read_text())['variants'])==2;continue
  ep=d.load(r);cache=c.load_cache(r);gt,valid,erased=d.labels(r,ep);visible=ep.O&valid;base=a.generate(cache['final'],a.initial_weight())[0];prior=json.loads((v.OUT/'evaluation'/r['job']['id']/'results.json').read_text());rec={'job':r['job'],'deployable':False,'GT_used_for_diagnostic_updates':True,'formal_test_accessed':False,'baseline':prior['baseline'],'full2D':prior['variants']['motion40_11_256_full'],'variants':{}}
  W=a.initial_weight();gself=torch.autograd.grad(f.full_loss(a,cache,ep,W),W)[0];gD=torch.autograd.grad(loss3d(a,cache,ep,W,gt,valid,erased,'GT_D'),W)[0];cos=lambda g:float(torch.nn.functional.cosine_similarity(g.flatten(),gD.flatten(),dim=0));rec['initial_direction']={'full2D_vs_GT_D':cos(gself)}
  for kind in ['GT_S','GT_D']:
   W=a.initial_weight();trace=[];start=time.time()
   for step in range(3):
    gs=torch.autograd.grad(f.full_loss(a,cache,ep,W),W)[0];loss=loss3d(a,cache,ep,W,gt,valid,erased,kind);go=torch.autograd.grad(loss,W)[0];assert torch.isfinite(gs).all() and torch.isfinite(go).all() and float(go.norm())>0
    if step==0:rec['initial_direction'][kind+'_vs_GT_D']=cos(go)
    matched=go*(gs.norm()/go.norm());trace.append({'step':step,'diagnostic_loss_m':float(loss),'full2D_norm':float(gs.norm()),'GT_norm':float(go.norm()),'matched_norm':float(matched.norm())});W=(W-lr*matched).detach().requires_grad_(True)
   pred,_=a.generate(cache['final'],W);assert torch.isfinite(pred.mesh_world).all() and torch.equal(pred.root_world,base.root_world);error=torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)*1000;rec['variants'][kind]={'trace':trace,'seconds':time.time()-start,'fast_weight_norm':float(W.norm()),'metrics':{'erased_pve_mm':float(error[erased].mean()),'visible_pve_mm':float(error[visible].mean()),'all_pve_mm':float(error[valid].mean())}};np.savez_compressed(folder/(kind+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  d.write(path,rec);print('diagnosed',r['job']['id'],flush=True)
 a.close()
def summary():
 gate();records=[json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text()) for r in rows()];result={}
 for kind in ['full2D','GT_S','GT_D']:
  mm=[r['full2D']['metrics'] if kind=='full2D' else r['variants'][kind]['metrics'] for r in records];x=np.array([r['baseline']['erased_pve_mm']-m['erased_pve_mm'] for r,m in zip(records,mm)]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);result[kind]={'diagnostic_only':kind!='full2D','gain_mm_source_equal':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'sources':len(x),'visible_gain_mm_source_equal':float(np.mean([r['baseline']['visible_pve_mm']-m['visible_pve_mm'] for r,m in zip(records,mm)]))}
 result['direction']={key:{'median':float(np.median([r['initial_direction'][key] for r in records])),'negative':sum(r['initial_direction'][key]<0 for r in records)} for key in records[0]['initial_direction']};d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=5);x=p.parse_args();{'plan':plan,'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
