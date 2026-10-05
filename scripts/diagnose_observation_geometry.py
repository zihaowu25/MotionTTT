"""Isolate pose evidence from fixed-root translation/scale errors in 2D recovery."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import diagnose_sampler_support as f
import validate_sampler_transfer as v
import run_transfer_recovery,run_transfer_coverage as c
import validate_diffusion_adaptation as d
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=ROOT/'assets/diagnostics/sampler_geometry_v9'
DOC=ROOT/'skills/plan/043_20261005_observation_geometry_protocol.md'
MODES=['translation','similarity']
def plan():
 v.gate();audit=json.loads((OUT/'anchor_audit.json').read_text());assert len(audit['records'])==138 and min(s['min_anchor_count'] for r in audit['records'] for s in r['support'])>=2
 d.write(OUT/'plan.json',{'parent_plan_sha256':d.sha256_file(v.OUT/'plan.json'),'source_sha256':d.sha256_file(__file__),'document_sha256':d.sha256_file(DOC),'anchor_audit_sha256':d.sha256_file(OUT/'anchor_audit.json'),'calibration_ids':[r['parent']['job']['id'] for r in f.s.rows() if r['job']['split']=='train'],'seeds':[11,29,47],'modes':MODES,'same_physical_inputs':True,'single2D_loss':True,'labels_used_for_deployable_updates':False,'diagnostic_GT_root_variant':True,'formal_test_accessed':False,'scale_fallback':'translation-only if <6 permitted anchor points or variance <1e-8; no target deletion'})
def gate():
 v.gate();p=json.loads((OUT/'plan.json').read_text());assert p['parent_plan_sha256']==d.sha256_file(v.OUT/'plan.json') and p['source_sha256']==d.sha256_file(__file__) and p['document_sha256']==d.sha256_file(DOC) and p['anchor_audit_sha256']==d.sha256_file(OUT/'anchor_audit.json');return p
def geometry_loss(a,cache,ep,W,mode,diagnostic_roots=None):
 losses=[]
 for i,support in enumerate(ep.support):
  cc=cache[f'support_{i}'];z=differentiable_sample(a,cc,W);pred=a.decode(z,cc['batch'],cc['root_weights'],True);roots=torch.einsum('n,tnc->tc',cc['root_weights'],cc['baseline_mesh']) if diagnostic_roots is None else diagnostic_roots;uv,_,legal=d.project_world(pred.centered_mesh+roots[:,None],ep.targets);mask=support.target_mask&ep.targets.frame_valid[:,None];assert bool(mask.any()) and not bool((mask&~legal).any());x=uv/ep.targets.image_size[:,None,:];y=ep.targets.uv/ep.targets.image_size[:,None,:]
  if mode=='GT_root':
   assert diagnostic_roots is not None;res=x-y
  else:
   assert diagnostic_roots is None
   anchors=support.task.context.allowed&ep.targets.frame_valid[:,None];assert not bool((anchors&~legal).any());weights=torch.where(anchors,ep.targets.confidence,torch.zeros_like(ep.targets.confidence));weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8);mx=(torch.where(anchors[...,None],x,torch.zeros_like(x))*weights[...,None]).sum(1,keepdim=True);my=(torch.where(anchors[...,None],y,torch.zeros_like(y))*weights[...,None]).sum(1,keepdim=True);dx=x-mx;dy=y-my
   if mode=='similarity':
    var=(torch.where(anchors,dx.square().sum(-1),torch.zeros_like(weights))*weights).sum(-1);cov=(torch.where(anchors,(dx*dy).sum(-1),torch.zeros_like(weights))*weights).sum(-1);valid_scale=(anchors.sum(-1)>=6)&(var>1e-8);scale=torch.where(valid_scale,(cov/var.clamp_min(1e-8)).clamp_min(1e-6),torch.ones_like(var));res=dx*scale[:,None,None]-dy
   else:res=dx-dy
  losses.append((torch.sqrt(res.square().sum(-1)+1e-6)-.001)[mask].mean())
 return torch.stack(losses).mean()
def calibrate(rank,workers):
 p=gate();a=f.setup();ws=f.weights(a);byid={r['job']['id']:r for r in c.rows()}
 for cid in p['calibration_ids'][rank::workers]:
  r=byid[cid];folder=OUT/'calibration';folder.mkdir(exist_ok=True);path=folder/(cid+'.json')
  if path.exists():continue
  ep=d.load(r);cache=c.load_cache(r);rec={'id':cid,'labels_read':False,'seeds':{}}
  for seed,basis in ws.items():
   a.basis=basis;W=a.initial_weight();g0=torch.autograd.grad(f.full_loss(a,cache,ep,W),W)[0];norms={mode:float(torch.autograd.grad(geometry_loss(a,cache,ep,W,mode),W)[0].norm()) for mode in MODES};assert all(np.isfinite(x) and x>0 for x in norms.values());rec['seeds'][seed]={'full_norm':float(g0.norm()),**norms}
  d.write(path,rec);print('calibrated',cid,flush=True)
 a.close()
def freeze():
 p=gate();records=[json.loads((OUT/'calibration'/(k+'.json')).read_text()) for k in p['calibration_ids']];old=json.loads((f.OUT/'calibration.json').read_text());vals={}
 for seed in ['11','29','47']:
  g0=float(np.median([r['seeds'][seed]['full_norm'] for r in records]));vals[seed]={mode:old['seeds'][seed]['full_lr']*g0/float(np.median([r['seeds'][seed][mode] for r in records])) for mode in MODES}
 d.write(OUT/'calibration.json',{'seeds':vals,'labels_read':False,'train_conditions':24,'record_sha256':{k:d.sha256_file(OUT/'calibration'/(k+'.json')) for k in p['calibration_ids']}});print(vals,flush=True)
def online(a,cache,ep,mode,lr,diagnostic_roots=None):
 W=a.initial_weight();trace=[];start=time.time()
 for step in range(3):
  loss=geometry_loss(a,cache,ep,W,mode,diagnostic_roots);grad=torch.autograd.grad(loss,W)[0];assert torch.isfinite(grad).all()
  if mode=='GT_root':
   gs=torch.autograd.grad(f.full_loss(a,cache,ep,W),W)[0];assert float(grad.norm())>0;grad=grad*(gs.norm()/grad.norm())
  trace.append({'step':step,'loss':float(loss),'gradient_norm':float(grad.norm())});W=(W-lr*grad).detach().requires_grad_(True)
 pred,_=a.generate(cache['final'],W);assert torch.isfinite(pred.mesh_world).all();return pred,{'trace':trace,'seconds':time.time()-start,'fast_weight_norm':float(W.norm()),'GT_root_used':diagnostic_roots is not None}
def evaluate(rank,workers):
 gate();cal=json.loads((OUT/'calibration.json').read_text());a=f.setup();ws=f.weights(a);zero=c.initial_basis(a);full_lr=json.loads((f.OUT/'calibration.json').read_text())['seeds']['11']['full_lr']
 for r in v.rows()[rank::workers]:
  folder=OUT/'evaluation'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);path=folder/'results.json'
  if path.exists():assert len(json.loads(path.read_text())['deployable'])==8;continue
  ep=d.load(r);cache=c.load_cache(r);pending=[]
  for seed,basis in ws.items():
   a.basis=basis
   for mode in MODES:
    pred,meta=online(a,cache,ep,mode,cal['seeds'][seed][mode]);pending.append((f'{mode}_{seed}',pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  a.basis=zero
  for mode in MODES:
   lr=float(np.median([cal['seeds'][seed][mode] for seed in ['11','29','47']]));pred,meta=online(a,cache,ep,mode,lr);pending.append((mode+'_random',pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  # All deployable outputs are completed before any GT loading.
  gt,valid,erased=d.labels(r,ep);visible=ep.O&valid;obs=d.load_observation_bundle(r['job']['row']['observations']);lab=d.load_motion_labels(r['job']['row']['labels'],obs.frame_ids).to('cuda');a.basis=ws['11'];oracle,ometa=online(a,cache,ep,'GT_root',full_lr,lab.root_world);base=a.generate(cache['final'],a.initial_weight())[0]
  def metric(mesh):
   err=torch.linalg.vector_norm(mesh.to('cuda')-gt,dim=-1)*1000;return {'erased_pve_mm':float(err[erased].mean()),'visible_pve_mm':float(err[visible].mean()),'all_pve_mm':float(err[valid].mean())}
  assert torch.equal(oracle.root_world,base.root_world);ometa['metrics']=metric(oracle.centered_mesh);rec={'job':r['job'],'baseline':metric(base.centered_mesh),'labels_used_for_deployable_updates':False,'deployable':{},'offline_diagnostic_GT_root':ometa};np.savez_compressed(folder/'GT_root_DIAGNOSTIC.npz',centered_mesh=oracle.centered_mesh.cpu().numpy(),root_world=oracle.root_world.cpu().numpy())
  for name,mesh,root,meta in pending:
   assert torch.equal(root,base.root_world.cpu()) and meta['GT_root_used'] is False;meta['metrics']=metric(mesh);rec['deployable'][name]=meta;np.savez_compressed(folder/(name+'.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy())
  d.write(path,rec);print('evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 gate();result={}
 for mode in MODES+['GT_root']:
  for reference in ['frozen','original_full']:
   groups={};vis={};allgain={};randomgroups={}
   for r in v.rows():
    rec=json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text());old=json.loads((v.OUT/'evaluation'/r['job']['id']/'results.json').read_text());values=[]
    for seed in ([11] if mode=='GT_root' else [11,29,47]):
     mm=rec['offline_diagnostic_GT_root']['metrics'] if mode=='GT_root' else rec['deployable'][f'{mode}_{seed}']['metrics'];rr=rec['baseline'] if reference=='frozen' else old['variants'][f'motion40_{seed}_256_full']['metrics'];values.append({k:rr[k]-mm[k] for k in ['erased_pve_mm','visible_pve_mm','all_pve_mm']})
    sg=r['job']['source_group'];groups.setdefault(sg,[]).append(np.mean([v['erased_pve_mm'] for v in values]));vis.setdefault(sg,[]).append(np.mean([v['visible_pve_mm'] for v in values]));allgain.setdefault(sg,[]).append(np.mean([v['all_pve_mm'] for v in values]))
    if mode!='GT_root':randomgroups.setdefault(sg,[]).append(rec['baseline']['erased_pve_mm']-rec['deployable'][mode+'_random']['metrics']['erased_pve_mm'])
   x=np.array([np.mean(v) for v in groups.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);result[mode+'_vs_'+reference]={'diagnostic_only':mode=='GT_root','gain_mm_source_equal':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'sources':21,'conditions':58,'visible_gain_mm_source_equal':float(np.mean([np.mean(v) for v in vis.values()])),'all_gain_mm_source_equal':float(np.mean([np.mean(v) for v in allgain.values()])),'source_gains':{k:float(np.mean(v)) for k,v in groups.items()},'random_vs_frozen_mm':None if mode=='GT_root' else float(np.mean([np.mean(v) for v in randomgroups.values()]))}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','calibrate','freeze','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=5);x=p.parse_args();{'plan':plan,'calibrate':lambda:calibrate(x.rank,x.workers),'freeze':freeze,'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
