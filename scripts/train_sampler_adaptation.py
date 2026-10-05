"""Development meta-training with the same complete sampler inside and outside."""
from pathlib import Path
import sys,json,argparse,time,fcntl
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import diagnose_sampler_support as f
import run_transfer_recovery
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=ROOT/'assets/diagnostics/sampler_meta_v6'
def plan():
 c.review_gate();f.gate();rs=c.train_rows('motion40');assert len(rs)==80
 OUT.mkdir(parents=True,exist_ok=True);d.write(OUT/'config.json',{'train_bank_sha256':{r['job']['id']:r['sha256'] for r in rs},'parent_config_sha256':d.sha256_file(c.OUT/'training_config.json'),'calibration_sha256':d.sha256_file(f.OUT/'calibration.json'),'review_sha256':d.sha256_file(c.OUT/'visual_audit/review.json'),'source_files':{str(p.relative_to(ROOT)):d.sha256_file(p) for p in [Path(__file__),ROOT/'scripts/diagnose_sampler_support.py',ROOT/'motionttt/backbones/differentiable_ddim.py']},'document_sha256':d.sha256_file(ROOT/'skills/plan/039_20261005_sampler_meta_protocol.md'),'seeds':[11,29,47],'budgets':[64,256],'inner_steps':3,'projection_lr':3e-4,'initial_basis_seed':20261005,'fast_init':'zero','inner':'single observed2D complete50step support recovery','outer':'single actual D root-centered3D complete50step motion recovery','full_second_order':True,'original_guidance_detaches_preserved':True,'labels_used_for_online_updates':False,'formal_test_accessed':False})
def config():
 c.review_gate();f.gate();cfg=json.loads((OUT/'config.json').read_text());assert cfg['parent_config_sha256']==d.sha256_file(c.OUT/'training_config.json') and cfg['calibration_sha256']==d.sha256_file(f.OUT/'calibration.json');assert cfg['review_sha256']==d.sha256_file(c.OUT/'visual_audit/review.json');assert cfg['document_sha256']==d.sha256_file(ROOT/'skills/plan/039_20261005_sampler_meta_protocol.md');assert all(d.sha256_file(ROOT/k)==v for k,v in cfg['source_files'].items());assert cfg['train_bank_sha256']=={r['job']['id']:r['sha256'] for r in c.train_rows('motion40')};return cfg

def adapt(a,cache,ep,lr,meta):
 W=a.initial_weight()
 for _ in range(3):
  loss=f.full_loss(a,cache,ep,W);g=torch.autograd.grad(loss,W,create_graph=meta)[0];assert torch.isfinite(g).all();W=W-lr*g
  if not meta:W=W.detach().requires_grad_(True)
 return W

def loss_on_episode(a,cache,ep,gt,mask,lr):
 W=adapt(a,cache,ep,lr,True);z=differentiable_sample(a,cache['final'],W);pred=a.decode(z,cache['final']['batch'],cache['final']['root_weights'],True);loss=(torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean();return loss,W

def train(seed,steps,smoke=False):
 cfg=config();dest=OUT/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
 with (dest/'train.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not smoke and (dest/f'training_{steps:04d}.json').exists():assert json.loads((dest/f'training_{steps:04d}.json').read_text())['complete'];return
  a=f.setup();a.basis=torch.nn.Parameter(c.initial_basis(a));initial=a.basis.detach().clone();opt=torch.optim.Adam([a.basis],lr=cfg['projection_lr']);lr=json.loads((f.OUT/'calibration.json').read_text())['seeds'][str(seed)]['full_lr'];rs=c.train_rows('motion40');rng=np.random.default_rng(seed);order=[]
  while len(order)<256:order.extend(rng.permutation(len(rs)).tolist())
  frozen={k:v.detach().clone() for k,v in a.provider.model.ws_model.named_parameters()};trace=[];begin=0
  if not smoke and steps>64:
   ck=torch.load(dest/'step_0064.pt',map_location='cuda',weights_only=True);assert ck['config']==cfg and ck['seed']==seed;assert d.sha256_file(dest/'step_0064.pt')==json.loads((dest/'step_0064.json').read_text())['sha256'];a.basis.data.copy_(ck['basis']);opt.load_state_dict(ck['optimizer']);trace=ck['trace'];begin=64
  start=time.time()
  for step in range(begin,1 if smoke else steps):
   r=rs[order[step]];ep=d.load(r);cache=c.load_cache(r);gt,valid,mask=d.labels(r,ep);loss,W=loss_on_episode(a,cache,ep,gt,mask,lr);opt.zero_grad(set_to_none=True);loss.backward();grad=a.basis.grad;assert grad is not None and torch.isfinite(grad).all() and float(grad.norm())>0;gn=float(grad.norm());torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step();assert torch.isfinite(a.basis).all();trace.append({'step':step+1,'condition_id':r['job']['id'],'loss_m':float(loss),'projection_gradient_norm':gn,'fast_weight_norm':float(W.norm()),'basis_relative_change':float((a.basis-initial).norm()/initial.norm()),'elapsed_seconds':time.time()-start});del ep,cache,gt,mask,loss,W,grad
   if (step+1)%8==0 or smoke:print({'seed':seed,**trace[-1]},flush=True)
   if not smoke and step+1 in cfg['budgets']:
    ck=dest/f'step_{step+1:04d}.pt';torch.save({'basis':a.basis.detach().cpu(),'optimizer':opt.state_dict(),'trace':trace.copy(),'config':cfg,'seed':seed,'step':step+1},ck);d.write(ck.with_suffix('.json'),{'sha256':d.sha256_file(ck),'step':step+1})
  assert all(torch.equal(v,frozen[k]) for k,v in a.provider.model.ws_model.named_parameters());record={'complete':True,'seed':seed,'steps':1 if smoke else steps,'seconds':time.time()-start,'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_backbone_unchanged':True,'trace':trace,'actual_full_second_order_backward':True,'formal_test_accessed':False};d.write(dest/('smoke.json' if smoke else f'training_{steps:04d}.json'),record);a.close()

def evaluate(rank,workers,budget):
 cfg=config();a=f.setup();weights={}
 for seed in cfg['seeds']:
  path=OUT/f'seed_{seed}'/f'step_{budget:04d}.pt';assert d.sha256_file(path)==json.loads(path.with_suffix('.json').read_text())['sha256'];ck=torch.load(path,map_location='cuda',weights_only=True);assert ck['config']==cfg;weights[str(seed)]=ck['basis']
 cal=json.loads((f.OUT/'calibration.json').read_text());rs=[r for r in c.rows() if r['job']['split']=='validation']
 for r in rs[rank::workers]:
  folder=OUT/f'evaluation_{budget}'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);path=folder/'results.json'
  if path.exists():assert len(json.loads(path.read_text())['variants'])==3;continue
  ep=d.load(r);cache=c.load_cache(r);pending=[]
  for seed,basis in weights.items():
   a.basis=basis;pred,meta=f.online(a,cache,ep,cal['seeds'][seed]['full_lr']);pending.append((seed,pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  gt,valid,erased=d.labels(r,ep);visible=ep.O&valid;base=a.generate(cache['final'],a.initial_weight())[0]
  def metric(mesh):
   err=torch.linalg.vector_norm(mesh.to('cuda')-gt,dim=-1)*1000;return {'erased_pve_mm':float(err[erased].mean()),'visible_pve_mm':float(err[visible].mean()),'all_pve_mm':float(err[valid].mean()),'rms_change_mm':float((mesh.to('cuda')-base.centered_mesh).square().sum(-1).mean().sqrt()*1000)}
  rec={'job':r['job'],'baseline':metric(base.centered_mesh),'variants':{},'labels_used_for_updates':False};np.savez_compressed(folder/'reference.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy(),visible_mask=visible.cpu().numpy())
  for seed,mesh,root,meta in pending:
   assert torch.equal(root,base.root_world.cpu());meta['metrics']=metric(mesh);meta['root_max_abs_m']=0.;rec['variants'][f'fullmeta_{seed}_{budget}']=meta;np.savez_compressed(folder/(f'fullmeta_{seed}_{budget}.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy())
  d.write(path,rec);print('evaluated',r['job']['id'],flush=True)
 a.close()

def summary(budget):
 cfg=config();result={};rs=[r for r in c.rows() if r['job']['split']=='validation']
 for refname in ['frozen','proxy_meta_full','random_full']:
  gs={};vis={};allgain={};seedgroups={str(s):{} for s in cfg['seeds']}
  for r in rs:
   rec=json.loads((OUT/f'evaluation_{budget}'/r['job']['id']/'results.json').read_text());prior=json.loads((ROOT/'assets/diagnostics/sampler_transfer_v5/evaluation'/r['job']['id']/'results.json').read_text());sg=r['job']['source_group'];values=[]
   for seed in cfg['seeds']:
    m=rec['variants'][f'fullmeta_{seed}_{budget}']['metrics'];ref=rec['baseline'] if refname=='frozen' else prior['variants'][f'motion40_{seed}_256_full' if refname=='proxy_meta_full' else 'untrained_full']['metrics'];v={k:ref[k]-m[k] for k in ['erased_pve_mm','visible_pve_mm','all_pve_mm']};values.append(v);seedgroups[str(seed)].setdefault(sg,[]).append(v['erased_pve_mm'])
   gs.setdefault(sg,[]).append(np.mean([v['erased_pve_mm'] for v in values]));vis.setdefault(sg,[]).append(np.mean([v['visible_pve_mm'] for v in values]));allgain.setdefault(sg,[]).append(np.mean([v['all_pve_mm'] for v in values]))
  x=np.array([np.mean(v) for v in gs.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);result[refname]={'gain_mm_source_equal':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'source_groups':len(gs),'conditions':len(rs),'visible_gain_mm_source_equal':float(np.mean([np.mean(v) for v in vis.values()])),'all_gain_mm_source_equal':float(np.mean([np.mean(v) for v in allgain.values()])),'seed_gains':{k:float(np.mean([np.mean(v) for v in vs.values()])) for k,vs in seedgroups.items()},'source_gains':{k:float(np.mean(v)) for k,v in gs.items()}}
 d.write(OUT/f'summary_{budget}.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','smoke','train','evaluate','summary']);p.add_argument('--seed',type=int,default=11);p.add_argument('--steps',type=int,default=64);p.add_argument('--budget',type=int,default=64);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args();{'plan':plan,'smoke':lambda:train(x.seed,1,True),'train':lambda:train(x.seed,x.steps),'evaluate':lambda:evaluate(x.rank,x.workers,x.budget),'summary':lambda:summary(x.budget)}[x.mode]()
