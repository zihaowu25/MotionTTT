"""Part-specific loss targets with identical physical support inputs and deployment."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import diagnose_sampler_support as f
import validate_sampler_transfer as v
import run_transfer_recovery,run_transfer_coverage as c
import validate_diffusion_adaptation as d
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=ROOT/'assets/diagnostics/sampler_part_v7'
DOC=ROOT/'skills/plan/040_20261005_part_recovery_protocol.md'
def plan():
 v.gate();audit=json.loads((OUT/'mask_audit.json').read_text());assert len(audit['records'])==138 and all(x['part']>0 for r in audit['records'] for x in r['counts'])
 d.write(OUT/'plan.json',{'parent_plan_sha256':d.sha256_file(v.OUT/'plan.json'),'calibration_sha256':d.sha256_file(f.OUT/'calibration.json'),'topology_sha256':d.sha256_file(ROOT/'assets/topology/declared_body_parts.json'),'mask_audit_sha256':d.sha256_file(OUT/'mask_audit.json'),'source_sha256':d.sha256_file(__file__),'document_sha256':d.sha256_file(DOC),'calibration_ids':[r['parent']['job']['id'] for r in f.s.rows() if r['job']['split']=='train'],'calibration':'original versus part loss gradient medians on same train DCS inputs only; no GT','online_loss':'same single full-sampler2D Charbonnier, target mask intersection with declared target limb ID','input_and_final_unchanged':True,'formal_test_accessed':False,'labels_used_for_updates':False})
def gate():
 v.gate();p=json.loads((OUT/'plan.json').read_text());assert p['parent_plan_sha256']==d.sha256_file(v.OUT/'plan.json') and p['calibration_sha256']==d.sha256_file(f.OUT/'calibration.json');assert p['source_sha256']==d.sha256_file(__file__) and p['document_sha256']==d.sha256_file(DOC) and p['topology_sha256']==d.sha256_file(ROOT/'assets/topology/declared_body_parts.json');assert p['mask_audit_sha256']==d.sha256_file(OUT/'mask_audit.json');return p

def part_loss(a,cache,ep,W,pid):
 # Physical task M remains unchanged; only the observed recovery loss domain shrinks.
 parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device=W.device);losses=[]
 for i,support in enumerate(ep.support):
  cc=cache[f'support_{i}'];z=differentiable_sample(a,cc,W);pred=a.decode(z,cc['batch'],cc['root_weights'],True);roots=torch.einsum('n,tnc->tc',cc['root_weights'],cc['baseline_mesh']);uv,_,legal=d.project_world(pred.centered_mesh+roots[:,None],ep.targets);mask=support.target_mask&ep.targets.frame_valid[:,None]&(parts==pid)[None];assert bool(mask.any()) and not bool((mask&~legal).any());res=(uv-ep.targets.uv)/ep.targets.image_size[:,None,:];losses.append((torch.sqrt(res.square().sum(-1)+1e-6)-.001)[mask].mean())
 return torch.stack(losses).mean()
def calibrate(rank,workers):
 p=gate();a=f.setup();ws=f.weights(a);byid={r['job']['id']:r for r in c.rows()};rs=[byid[k] for k in p['calibration_ids']]
 for r in rs[rank::workers]:
  dest=OUT/'calibration'/(r['job']['id']+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():continue
  ep=d.load(r);cache=c.load_cache(r);rec={'id':r['job']['id'],'labels_read':False,'seeds':{}}
  for seed,basis in ws.items():
   a.basis=basis;W=a.initial_weight();g0=torch.autograd.grad(f.full_loss(a,cache,ep,W),W)[0];g1=torch.autograd.grad(part_loss(a,cache,ep,W,r['job']['part_id']),W)[0];assert torch.isfinite(g0).all() and torch.isfinite(g1).all() and float(g1.norm())>0;rec['seeds'][seed]={'full_norm':float(g0.norm()),'part_norm':float(g1.norm()),'cosine':float(torch.nn.functional.cosine_similarity(g0.flatten(),g1.flatten(),dim=0))}
  d.write(dest,rec);print('calibrated',r['job']['id'],flush=True)
 a.close()
def freeze():
 p=gate();records=[json.loads((OUT/'calibration'/(k+'.json')).read_text()) for k in p['calibration_ids']];old=json.loads((f.OUT/'calibration.json').read_text());vals={}
 for seed in ['11','29','47']:
  g0=float(np.median([r['seeds'][seed]['full_norm'] for r in records]));g1=float(np.median([r['seeds'][seed]['part_norm'] for r in records]));vals[seed]={'full_norm':g0,'part_norm':g1,'part_lr':old['seeds'][seed]['full_lr']*g0/g1}
 d.write(OUT/'calibration.json',{'seeds':vals,'labels_read':False,'train_conditions':len(records),'record_sha256':{k:d.sha256_file(OUT/'calibration'/(k+'.json')) for k in p['calibration_ids']}});print(vals,flush=True)
def online(a,cache,ep,pid,lr):
 W=a.initial_weight();trace=[];start=time.time()
 for i in range(3):
  loss=part_loss(a,cache,ep,W,pid);g=torch.autograd.grad(loss,W)[0];assert torch.isfinite(g).all();trace.append({'step':i,'loss':float(loss),'gradient_norm':float(g.norm())});W=(W-lr*g).detach().requires_grad_(True)
 after=float(part_loss(a,cache,ep,W,pid));pred,_=a.generate(cache['final'],W);assert torch.isfinite(pred.mesh_world).all();return pred,{'trace':trace,'support_loss_after':after,'fast_weight_norm':float(W.norm()),'seconds':time.time()-start}
def evaluate(rank,workers):
 gate();cal=json.loads((OUT/'calibration.json').read_text());a=f.setup();ws=f.weights(a)
 for r in v.rows()[rank::workers]:
  folder=OUT/'evaluation'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);path=folder/'results.json'
  if path.exists():assert len(json.loads(path.read_text())['variants'])==3;continue
  ep=d.load(r);cache=c.load_cache(r);pending=[]
  for seed,basis in ws.items():
   a.basis=basis;pred,meta=online(a,cache,ep,r['job']['part_id'],cal['seeds'][seed]['part_lr']);pending.append((seed,pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  # Offline metrics only after all deployable outputs.
  gt,valid,erased=d.labels(r,ep);visible=ep.O&valid;base=a.generate(cache['final'],a.initial_weight())[0]
  def metric(mesh):
   err=torch.linalg.vector_norm(mesh.to('cuda')-gt,dim=-1)*1000;return {'erased_pve_mm':float(err[erased].mean()),'visible_pve_mm':float(err[visible].mean()),'all_pve_mm':float(err[valid].mean())}
  rec={'job':r['job'],'baseline':metric(base.centered_mesh),'variants':{},'labels_used_for_updates':False,'calibration_sha256':d.sha256_file(OUT/'calibration.json')}
  for seed,mesh,root,meta in pending:
   assert torch.equal(root,base.root_world.cpu());meta['metrics']=metric(mesh);meta['root_max_abs_m']=0.;rec['variants'][f'part_{seed}']=meta;np.savez_compressed(folder/(f'part_{seed}.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy())
  d.write(path,rec);print('evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 gate();result={}
 for comp in ['frozen','full']:
  groups={};vis={};overall={}
  for r in v.rows():
   rec=json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text());old=json.loads((v.OUT/'evaluation'/r['job']['id']/'results.json').read_text());vals=[]
   for seed in [11,29,47]:
    mm=rec['variants'][f'part_{seed}']['metrics'];rr=old['baseline'] if comp=='frozen' else old['variants'][f'motion40_{seed}_256_full']['metrics'];vals.append({k:rr[k]-mm[k] for k in ['erased_pve_mm','visible_pve_mm','all_pve_mm']})
   sg=r['job']['source_group'];groups.setdefault(sg,[]).append(np.mean([x['erased_pve_mm'] for x in vals]));vis.setdefault(sg,[]).append(np.mean([x['visible_pve_mm'] for x in vals]));overall.setdefault(sg,[]).append(np.mean([x['all_pve_mm'] for x in vals]))
  x=np.array([np.mean(v) for v in groups.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);result[comp]={'gain_mm_source_equal':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'source_groups':len(x),'conditions':58,'visible_gain_mm_source_equal':float(np.mean([np.mean(v) for v in vis.values()])),'all_gain_mm_source_equal':float(np.mean([np.mean(v) for v in overall.values()])),'source_gains':{k:float(np.mean(v)) for k,v in groups.items()}}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','calibrate','freeze','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=5);x=p.parse_args();{'plan':plan,'calibrate':lambda:calibrate(x.rank,x.workers),'freeze':freeze,'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
