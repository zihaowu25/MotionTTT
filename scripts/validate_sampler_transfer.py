"""Development-only sampler transfer over all already-audited validation sources."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import diagnose_sampler_support as f
import run_transfer_recovery
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
OUT=ROOT/'assets/diagnostics/sampler_transfer_v5'
def rows():return [r for r in c.rows() if r['job']['split']=='validation']
def plan():
 c.review_gate();f.gate();rs=rows();assert len(rs)==58 and len({r['job']['source_group'] for r in rs})==21
 OUT.mkdir(parents=True,exist_ok=True)
 d.write(OUT/'plan.json',{'condition_ids':[r['job']['id'] for r in rs],'index_sha256':d.sha256_file(c.OUT/'episode_index.json'),'review_sha256':d.sha256_file(c.OUT/'visual_audit/review.json'),'calibration_sha256':d.sha256_file(f.OUT/'calibration.json'),'source_files':{str(p.relative_to(ROOT)):d.sha256_file(p) for p in [Path(__file__),ROOT/'scripts/diagnose_sampler_support.py']},'document_sha256':d.sha256_file(ROOT/'skills/plan/037_20261005_sampler_transfer_protocol.md'),'protocol':'Existing D+C+S support inputs; full50DDIM single2D loss versus same-input frozen replay; same deployment and fixed final-step, same calibration from train DS, no retuning','formal_test_accessed':False,'labels_used_for_updates':False})
def gate():
 c.review_gate();f.gate();p=json.loads((OUT/'plan.json').read_text());assert p['index_sha256']==d.sha256_file(c.OUT/'episode_index.json') and p['review_sha256']==d.sha256_file(c.OUT/'visual_audit/review.json') and p['calibration_sha256']==d.sha256_file(f.OUT/'calibration.json');assert all(d.sha256_file(ROOT/k)==v for k,v in p['source_files'].items());assert p['document_sha256']==d.sha256_file(ROOT/'skills/plan/037_20261005_sampler_transfer_protocol.md');return p

def evaluate(rank,workers):
 gate();a=f.setup();ws=f.weights(a);cal=json.loads((f.OUT/'calibration.json').read_text());basis0=c.initial_basis(a);options=[(f'motion40_{seed}_256_full',basis,cal['seeds'][seed]['full_lr']) for seed,basis in ws.items()]+[('untrained_full',basis0,float(np.median([v['full_lr'] for v in cal['seeds'].values()])))]
 for r in rows()[rank::workers]:
  folder=OUT/'evaluation'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);dest=folder/'results.json'
  if dest.exists():assert len(json.loads(dest.read_text())['variants'])==4;continue
  ep=d.load(r);cache=c.load_cache(r);pending=[]
  for key,basis,lr in options:
   a.basis=basis;pred,meta=f.online(a,cache,ep,lr);pending.append((key,pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  # Labels are accessed only after all four deployable outputs have been produced.
  gt,valid,erased=d.labels(r,ep);visible=ep.O&valid;base=a.generate(cache['final'],a.initial_weight())[0]
  def metric(mesh):
   error=torch.linalg.vector_norm(mesh.to('cuda')-gt,dim=-1)*1000
   return {'erased_pve_mm':float(error[erased].mean()),'visible_pve_mm':float(error[visible].mean()),'all_pve_mm':float(error[valid].mean()),'rms_change_mm':float((mesh.to('cuda')-base.centered_mesh).square().sum(-1).mean().sqrt()*1000)}
  rec={'job':r['job'],'bank_sha256':r['sha256'],'baseline':metric(base.centered_mesh),'labels_used_for_updates':False,'variants':{}};np.savez_compressed(folder/'reference.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy(),visible_mask=visible.cpu().numpy())
  for key,mesh,root,meta in pending:
   assert torch.equal(root,base.root_world.cpu());meta['metrics']=metric(mesh);meta['root_max_abs_m']=0.;rec['variants'][key]=meta;np.savez_compressed(folder/(key+'.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy())
  d.write(dest,rec);print('evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 gate();rs=rows();result={}
 for kind in ['trained_full_vs_frozen','trained_full_vs_chunk','untrained_full_vs_frozen','trained_full_vs_untrained_full']:
  gs={};vis={};overall={};per_seed={str(s):{} for s in [11,29,47]}
  for r in rs:
   rec=json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text());old=json.loads((c.OUT/'evaluation'/r['job']['id']/'results.json').read_text());g=r['job']['source_group'];values=[]
   for seed in [11,29,47]:
    first=rec['variants']['untrained_full' if kind=='untrained_full_vs_frozen' else f'motion40_{seed}_256_full']['metrics'];second=old['variants'][f'motion40_{seed}_256']['metrics'] if kind=='trained_full_vs_chunk' else rec['variants']['untrained_full']['metrics'] if kind=='trained_full_vs_untrained_full' else rec['baseline'];values.append({k:second[k]-first[k] for k in ['erased_pve_mm','visible_pve_mm','all_pve_mm']});per_seed[str(seed)].setdefault(g,[]).append(values[-1]['erased_pve_mm'])
   gs.setdefault(g,[]).append(np.mean([v['erased_pve_mm'] for v in values]));vis.setdefault(g,[]).append(np.mean([v['visible_pve_mm'] for v in values]));overall.setdefault(g,[]).append(np.mean([v['all_pve_mm'] for v in values]))
  x=np.array([np.mean(v) for v in gs.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);result[kind]={'conditions':len(rs),'sources':len(gs),'gain_mm_source_equal':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'visible_gain_mm_source_equal':float(np.mean([np.mean(v) for v in vis.values()])),'all_gain_mm_source_equal':float(np.mean([np.mean(v) for v in overall.values()])),'source_gains':{k:float(np.mean(v)) for k,v in gs.items()},'seed_gains':{k:float(np.mean([np.mean(v) for v in sg.values()])) for k,sg in per_seed.items()}}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args();{'plan':plan,'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
