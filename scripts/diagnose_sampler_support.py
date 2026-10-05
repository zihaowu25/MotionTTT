"""One 2D recovery objective: frozen replay versus complete support sampling."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import evaluate_support_context as s
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
from train_diffusion_pilot import chunk_recovery
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=ROOT/'assets/diagnostics/sampler_support_v4'
def weights(a):
 result={}
 for seed in [11,29,47]:
  f=c.OUT/'training'/f'motion40_seed_{seed}'/'step_0256.pt';assert d.sha256_file(f)==json.loads(f.with_suffix('.json').read_text())['sha256'];result[str(seed)]=torch.load(f,map_location='cuda',weights_only=True)['basis']
 return result

def plan():
 s.gate();OUT.mkdir(parents=True,exist_ok=True);rs=s.rows();d.write(OUT/'plan.json',{'condition_ids':[r['job']['id'] for r in rs],'input_index_sha256':d.sha256_file(s.OUT/'episode_index.json'),'input_review_sha256':d.sha256_file(s.OUT/'visual_audit/review.json'),'config':c.config(),'document_sha256':d.sha256_file(ROOT/'skills/plan/035_20261005_sampler_support_protocol.md'),'source_files':{str(p.relative_to(ROOT)):d.sha256_file(p) for p in [Path(__file__),ROOT/'scripts/evaluate_support_context.py',ROOT/'motionttt/backbones/differentiable_ddim.py']},'labels_used_for_online_updates':False,'formal_test_accessed':False,'calibration':'per seed train-only self-gradient median ratio; fixed before validation','seeds':[11,29,47]})
def gate():
 s.gate();p=json.loads((OUT/'plan.json').read_text());assert p['input_index_sha256']==d.sha256_file(s.OUT/'episode_index.json') and p['input_review_sha256']==d.sha256_file(s.OUT/'visual_audit/review.json');assert all(d.sha256_file(ROOT/f)==h for f,h in p['source_files'].items());return p

def full_loss(a,cache,ep,W):
 """Online boundary: observed 2D support targets only; no labels or GT paths."""
 ls=[]
 for i,support in enumerate(ep.support):
  cc=cache[f'support_{i}'];z=differentiable_sample(a,cc,W);pred=a.decode(z,cc['batch'],cc['root_weights'],True);roots=torch.einsum('n,tnc->tc',cc['root_weights'],cc['baseline_mesh']);uv,_,legal=d.project_world(pred.centered_mesh+roots[:,None],ep.targets);mask=support.target_mask&ep.targets.frame_valid[:,None];assert not bool((mask&~legal).any()),'Illegal fixed support target in full sampler';res=(uv-ep.targets.uv)/ep.targets.image_size[:,None,:];ls.append((torch.sqrt(res.square().sum(-1)+1e-6)-.001)[mask].mean())
 return torch.stack(ls).mean()

def setup():
 a=DiffusionAdapter(d.provider());torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;return a

def calibrate(rank,workers):
 gate();a=setup();ws=weights(a);rs=[r for r in s.rows() if r['job']['split']=='train']
 for r in rs[rank::workers]:
  f=OUT/'calibration'/(r['job']['id']+'.json');f.parent.mkdir(parents=True,exist_ok=True)
  if f.exists():continue
  ep=d.load(r);cache=s.load_cache(r);rec={'condition_id':r['job']['id'],'source_group':r['job']['source_group'],'labels_read':False,'seeds':{}}
  # Exact W0 forward check uses original deployed sampler, independent of labels.
  W=a.initial_weight();errors=[]
  for i in range(2):
   cc=cache[f'support_{i}'];z=differentiable_sample(a,cc,W);p=a.decode(z,cc['batch'],cc['root_weights'],True);original=a.generate(cc,W)[0];error=float((p.centered_mesh-original.centered_mesh).abs().max());assert error<1e-5;errors.append(error);del z,p,original
  rec['zero_forward_max_abs_m']=errors
  for seed,basis in ws.items():
   a.basis=basis;W=a.initial_weight();lc=chunk_recovery(a,cache,ep,W,'2d',None);gc=torch.autograd.grad(lc,W)[0];lf=full_loss(a,cache,ep,W);gf=torch.autograd.grad(lf,W)[0];assert torch.isfinite(gc).all() and torch.isfinite(gf).all() and float(gf.norm())>0;rec['seeds'][seed]={'chunk_norm':float(gc.norm()),'full_norm':float(gf.norm()),'self_direction_cosine':float(torch.nn.functional.cosine_similarity(gc.flatten(),gf.flatten(),dim=0))}
  d.write(f,rec);print('calibrated',r['job']['id'],flush=True)
 a.close()
def freeze():
 p=gate();rs=[r for r in s.rows() if r['job']['split']=='train'];recs=[json.loads((OUT/'calibration'/(r['job']['id']+'.json')).read_text()) for r in rs];vals={}
 for seed in map(str,p['seeds']):
  cn=float(np.median([r['seeds'][seed]['chunk_norm'] for r in recs]));fn=float(np.median([r['seeds'][seed]['full_norm'] for r in recs]));vals[seed]={'chunk_median_norm':cn,'full_median_norm':fn,'full_lr':p['config']['inner_lr']*cn/fn}
 d.write(OUT/'calibration.json',{'seeds':vals,'train_conditions':len(rs),'record_sha256':{r['condition_id']:d.sha256_file(OUT/'calibration'/(r['condition_id']+'.json')) for r in recs},'labels_read':False});print(vals,flush=True)

def online(a,cache,ep,lr):
 W=a.initial_weight();trace=[];start=time.time()
 for i in range(3):
  loss=full_loss(a,cache,ep,W);g=torch.autograd.grad(loss,W)[0];assert torch.isfinite(g).all();trace.append({'step':i,'loss':float(loss),'gradient_norm':float(g.norm())});W=(W-lr*g).detach().requires_grad_(True)
 after=float(full_loss(a,cache,ep,W));pred,_=a.generate(cache['final'],W);assert torch.isfinite(pred.mesh_world).all();return pred,{'trace':trace,'support_loss_after':after,'fast_weight_norm':float(W.norm()),'seconds':time.time()-start}

def evaluate(rank,workers):
 p=gate();cal=json.loads((OUT/'calibration.json').read_text());a=setup();ws=weights(a)
 for r in s.rows()[rank::workers]:
  ep=d.load(r);cache=s.load_cache(r);folder=OUT/'evaluation'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);file=folder/'results.json'
  if file.exists():assert len(json.loads(file.read_text())['variants'])==3;continue
  # Label-free online outputs first. Labels below are offline diagnostics only.
  pending=[]
  for seed,basis in ws.items():
   a.basis=basis;pred,meta=online(a,cache,ep,cal['seeds'][seed]['full_lr']);pending.append((seed,pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  gt,valid,erased=d.labels(r['parent'],ep);visible=ep.O&valid;base=a.generate(cache['final'],a.initial_weight())[0];rec={'job':r['job'],'variants':{},'labels_used_for_updates':False,'calibration_sha256':d.sha256_file(OUT/'calibration.json')};np.savez_compressed(folder/'reference.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy(),visible_mask=visible.cpu().numpy())
  for seed,mesh,root,meta in pending:
   assert torch.equal(root,base.root_world.cpu());error=torch.linalg.vector_norm(mesh.to('cuda')-gt,dim=-1)*1000;a.basis=ws[seed];W=a.initial_weight();lc=chunk_recovery(a,cache,ep,W,'2d',None);gc=torch.autograd.grad(lc,W)[0];lf=full_loss(a,cache,ep,W);gf=torch.autograd.grad(lf,W)[0];z=differentiable_sample(a,cache['final'],W);pr=a.decode(z,cache['final']['batch'],cache['final']['root_weights'],True);lg=(torch.sqrt((pr.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[erased].mean();gg=torch.autograd.grad(lg,W)[0];cos=lambda x:float(torch.nn.functional.cosine_similarity(x.flatten(),gg.flatten(),dim=0));meta['offline_direction']={'chunk_vs_GT_D_cosine':cos(gc),'full_vs_GT_D_cosine':cos(gf),'GT_gradient_online':False};meta['metrics']={'erased_pve_mm':float(error[erased].mean()),'visible_pve_mm':float(error[visible].mean()),'all_pve_mm':float(error[valid].mean()),'rms_change_mm':float((mesh.to('cuda')-base.centered_mesh).square().sum(-1).mean().sqrt()*1000)};meta['root_max_abs_m']=0.;rec['variants'][f'motion40_{seed}_256_full']=meta;np.savez_compressed(folder/(f'motion40_{seed}_256_full.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy())
  d.write(file,rec);print('evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 gate();result={}
 for split in ['train','validation']:
  gs={};direction={'chunk':[],'full':[]};timing=[]
  for r in [r for r in s.rows() if r['job']['split']==split]:
   full=json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text());old=json.loads((s.OUT/'evaluation'/r['job']['id']/'results.json').read_text());g=gs.setdefault(r['job']['source_group'],[]);vals=[]
   for seed in [11,29,47]:
    ff=full['variants'][f'motion40_{seed}_256_full'];mm=ff['metrics'];rr=old['variants'][f'motion40_{seed}_256_DS']['metrics'];vals.append({'full_vs_chunk':rr['erased_pve_mm']-mm['erased_pve_mm'],'full_vs_frozen':old['baseline']['erased_pve_mm']-mm['erased_pve_mm'],'visible_vs_frozen':old['baseline']['visible_pve_mm']-mm['visible_pve_mm']});direction['chunk'].append(ff['offline_direction']['chunk_vs_GT_D_cosine']);direction['full'].append(ff['offline_direction']['full_vs_GT_D_cosine']);timing.append(ff['seconds'])
   g.append({k:float(np.mean([v[k] for v in vals])) for k in vals[0]})
  gains={}
  for k in ['full_vs_chunk','full_vs_frozen','visible_vs_frozen']:
   x=np.array([np.mean([v[k] for v in g]) for g in gs.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);gains[k]={'gain_mm_source_equal':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'source_gains':dict(zip(gs,x.tolist()))}
  result[split]={'source_groups':len(gs),'gains':gains,'offline_gradient_cosine':{k:{'median':float(np.median(v)),'negative':int((np.array(v)<0).sum()),'count':len(v)} for k,v in direction.items()},'median_online_seconds':float(np.median(timing))}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','calibrate','freeze','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args();{'plan':plan,'calibrate':lambda:calibrate(x.rank,x.workers),'freeze':freeze,'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
