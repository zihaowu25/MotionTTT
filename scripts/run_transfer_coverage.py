"""Controlled coverage/step-budget curves for diffusion-internal support transfer."""
from pathlib import Path
import argparse,json,sys,time,subprocess
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import validate_diffusion_adaptation as d
import train_sampling_alignment as t
from train_diffusion_pilot import chunk_recovery
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
OUT=ROOT/'assets/diagnostics/diffusion_transfer_v2'
def config_plan():
 c={'pools':['old8','source25','motion40'],'seeds':[11,29,47],'budgets':[64,256,1024],'first_stage_steps':256,'inner_steps':3,'inner_lr':.03294366226671598,'projection_lr':3e-4,'rank':96,'fast_init':'fixed zero','training_precision':'FP32','frozen_condition_precision':'original TF32','evaluation_precision':'FP32','outer':'single erased root-centered PVE after original-semantics 50-step guided DDIM','batch_episodes':1,'ordering':'seeded reshuffled complete condition permutations; no checkpoint metric selection','source_files':{str(f.relative_to(ROOT)):d.sha256_file(f) for f in [Path(__file__),ROOT/'motionttt/backbones/diffusion_adapter.py',ROOT/'motionttt/backbones/diffusion_chunks.py',ROOT/'motionttt/backbones/differentiable_ddim.py',ROOT/'scripts/train_diffusion_pilot.py']},'preparation_plan_sha256':d.sha256_file(OUT/'preparation_plan.json'),'formal_test_accessed':False};d.write(OUT/'training_config.json',c)
def config():
 c=json.loads((OUT/'training_config.json').read_text());assert d.sha256_file(OUT/'preparation_plan.json')==c['preparation_plan_sha256']
 for f,h in c['source_files'].items():assert d.sha256_file(ROOT/f)==h,(f,'source drift')
 return c

def rows():return json.loads((OUT/'episode_index.json').read_text())
def train_rows(pool):
 p=json.loads((OUT/'preparation_plan.json').read_text());bank=p['reused'] if pool=='old8' else rows();keep=set(p['pool_clips'][pool]);return [r for r in bank if r['job']['split']=='train' and r['job']['clip_id'] in keep]
def review_gate(pool=None):
 if pool=='old8':
  from run_observation_adaptation import audit_gate
  audit_gate();return
 review=json.loads((OUT/'visual_audit/review.json').read_text());assert review['approved'] and review['actual_image_inspection'];assert review['plan_sha256']==d.sha256_file(OUT/'preparation_plan.json') and review['index_sha256']==d.sha256_file(OUT/'episode_index.json')
 for f in review['sheets']:assert d.sha256_file(f['path'])==f['sha256']
 assert {r['job']['id'] for r in rows()}==set(review['condition_ids'])

def cache_path(r):
 old=d.OUT/'cache'/(r['job']['id']+'.pt')
 if old.exists():return old
 return OUT/'cache'/(r['job']['id']+'.pt')
def load_cache(r):
 path=cache_path(r);receipt=json.loads(path.with_suffix('.json').read_text());assert d.sha256_file(path)==receipt['sha256'];torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);state=torch.load(path,map_location='cuda',weights_only=True);assert state['bank_sha256']==r['sha256'] and state['contains_labels'] is False;return state['caches']
def cache_worker(rank,workers):
 config();prov=d.provider();a=DiffusionAdapter(prov)
 for r in rows()[rank::workers]:
  path=cache_path(r)
  if path.exists():assert d.sha256_file(path)==json.loads(path.with_suffix('.json').read_text())['sha256'];continue
  torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;ep=d.load(r);start=time.time();c={name:a.prepare(task,seed) for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]}
  error=float((c['final']['baseline_mesh']-ep.final_task.proposal.mesh_world()).abs().max());assert error<1e-5,error;path.parent.mkdir(parents=True,exist_ok=True);torch.save({'contains_labels':False,'bank_sha256':r['sha256'],'caches':d.tree(c,'cpu')},path);d.write(path.with_suffix('.json'),{'sha256':d.sha256_file(path),'contains_labels':False,'baseline_max_abs_m':error,'seconds':time.time()-start});print('cache',r['job']['id'],flush=True)
 a.close()
def train(pool,seed,steps):
 cfg=config();review_gate(pool);rs=train_rows(pool);expected={'old8':16,'source25':50,'motion40':80}[pool];assert len(rs)==expected,(pool,len(rs));dest=OUT/'training'/f'{pool}_seed_{seed}';dest.mkdir(parents=True,exist_ok=True);import fcntl
 with (dest/'training.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);record=dest/f'training_{steps:04d}.json'
  if record.exists():assert json.loads(record.read_text())['complete'];print('already complete',pool,seed,steps);return
  prov=d.provider();a=DiffusionAdapter(prov,96);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;a.basis=torch.nn.Parameter(a.basis.clone());initial=a.basis.detach().clone();opt=torch.optim.Adam([a.basis],lr=cfg['projection_lr']);resident=[]
  for r in rs:
   ep=d.load(r);c=load_cache(r);gt,valid,erased=d.labels(r,ep);resident.append((ep,c,gt,erased))
  rng=np.random.default_rng(seed);order=[]
  while len(order)<max(cfg['budgets']):order.extend(rng.permutation(len(rs)).tolist())
  trace=[];begin=0
  if steps>cfg['first_stage_steps']:
   previous=dest/'step_0256.pt';ck=torch.load(previous,map_location='cuda',weights_only=True);assert ck['config']==cfg;a.basis.data.copy_(ck['basis']);opt.load_state_dict(ck['optimizer']);trace=ck['trace'];begin=256
  frozen={k:v.detach().clone() for k,v in prov.model.ws_model.named_parameters()};start=time.time()
  for step in range(begin,steps):
   ep,c,gt,erased=resident[order[step]];W=t.adapt(a,c,ep,a.initial_weight(),cfg,True);z=differentiable_sample(a,c['final'],W);pred=a.decode(z,c['final']['batch'],c['final']['root_weights'],True);loss=(torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[erased].mean();opt.zero_grad(set_to_none=True);loss.backward();assert a.basis.grad is not None and torch.isfinite(a.basis.grad).all();gn=float(a.basis.grad.norm());torch.nn.utils.clip_grad_norm_([a.basis],1.);opt.step();assert torch.isfinite(a.basis).all();trace.append({'step':step+1,'loss_m':float(loss),'projection_gradient_norm':gn,'basis_relative_change':float((a.basis-initial).norm()/initial.norm()),'condition_id':rs[order[step]]['job']['id']})
   if (step+1)%32==0:print(pool,seed,trace[-1],flush=True)
   if step+1 in cfg['budgets']:
    ck=dest/f'step_{step+1:04d}.pt';torch.save({'basis':a.basis.detach().cpu(),'optimizer':opt.state_dict(),'trace':trace.copy(),'config':cfg,'pool':pool,'seed':seed,'step':step+1,'train_bank_sha256':{r['job']['id']:r['sha256'] for r in rs}},ck);d.write(ck.with_suffix('.json'),{'sha256':d.sha256_file(ck),'step':step+1})
  assert all(torch.equal(v,frozen[k]) for k,v in prov.model.ws_model.named_parameters());d.write(record,{'complete':True,'trace':trace,'training_pool':pool,'training_conditions':len(rs),'training_motion_ids':len({r['job']['row']['source_motion_id'] for r in rs}),'seconds':time.time()-start,'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_backbone_unchanged':True,'last_checkpoint_sha256':d.sha256_file(dest/f'step_{steps:04d}.pt')});a.close()
def evaluate(rank,workers,budgets):
 cfg=config();review_gate();prov=d.provider();a=DiffusionAdapter(prov);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;weights={}
 for pool in cfg['pools']:
  for seed in cfg['seeds']:
   for budget in budgets:
    f=OUT/'training'/f'{pool}_seed_{seed}'/f'step_{budget:04d}.pt';assert d.sha256_file(f)==json.loads(f.with_suffix('.json').read_text())['sha256'];weights[f'{pool}_{seed}_{budget}']=torch.load(f,map_location='cuda',weights_only=True)['basis']
 val=[r for r in rows() if r['job']['split']=='validation']
 for r in val[rank::workers]:
  dest=OUT/'evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True);ep=d.load(r);c=load_cache(r);base=a.generate(c['final'],a.initial_weight())[0];gt,valid,erased=d.labels(r,ep);visible=ep.O&valid
  def metrics(pred):
   m=d.metric(pred,gt,valid,erased,base.centered_mesh);m['visible_pve_mm']=float(torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[visible].mean()*1000);m['root_max_abs_m']=float((pred.root_world-base.root_world).abs().max());return m
  file=dest/'results.json';rec=json.loads(file.read_text()) if file.exists() else {'job':r['job'],'bank_sha256':r['sha256'],'baseline':metrics(base),'variants':{},'labels_used_for_updates':False};np.savez_compressed(dest/'reference.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy(),visible_mask=visible.cpu().numpy())
  for name,basis in [('untrained',initial_basis(a)),*weights.items()]:
   if name in rec['variants']:continue
   a.basis=basis;W=a.initial_weight();trace=[]
   for _ in range(3):
    loss=chunk_recovery(a,c,ep,W,'2d',None);g=torch.autograd.grad(loss,W)[0];trace.append({'loss':float(loss),'gradient_norm':float(g.norm())});W=(W-cfg['inner_lr']*g).detach().requires_grad_(True)
   after=float(chunk_recovery(a,c,ep,W,'2d',None));pred,_=a.generate(c['final'],W);assert torch.isfinite(pred.mesh_world).all();rec['variants'][name]={'metrics':metrics(pred),'support_trace':trace,'support_loss_after':after};np.savez_compressed(dest/(name+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy());d.write(file,rec)
  print('evaluated',r['job']['id'],flush=True)
 a.close()
def initial_basis(a):
 g=torch.Generator(device='cpu').manual_seed(20261005);return torch.linalg.qr(torch.randn(512,96,generator=g),mode='reduced').Q.to(a.provider.device)
def summarize(budgets):
 cfg=config();val=[r for r in rows() if r['job']['split']=='validation'];recs=[json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text()) for r in val];result={}
 for pool,budget in [('untrained',0)]+[(p,b) for p in cfg['pools'] for b in budgets]:
  groups={};visible={};allgain={};values=[];rms=[]
  for r in recs:
   keys=['untrained'] if pool=='untrained' else [f'{pool}_{s}_{budget}' for s in cfg['seeds']];met=[r['variants'][k]['metrics'] for k in keys];sg=r['job']['source_group'];groups.setdefault(sg,[]).append(r['baseline']['erased_pve_mm']-np.mean([m['erased_pve_mm'] for m in met]));visible.setdefault(sg,[]).append(r['baseline']['visible_pve_mm']-np.mean([m['visible_pve_mm'] for m in met]));allgain.setdefault(sg,[]).append(r['baseline']['all_pve_mm']-np.mean([m['all_pve_mm'] for m in met]));values.extend(m['erased_pve_mm'] for m in met);rms.extend(m['rms_change_mm'] for m in met)
  gs=np.array([np.mean(v) for v in groups.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(gs,(10000,len(gs))).mean(1),[.025,.975]);result[f'{pool}_{budget}']={'gain_mm_source_equal':float(gs.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((gs>0).sum()),'sources':len(gs),'pooled_pve_mm':float(np.mean(values)),'visible_gain_mm_source_equal':float(np.mean([np.mean(v) for v in visible.values()])),'all_gain_mm_source_equal':float(np.mean([np.mean(v) for v in allgain.values()])),'mean_output_rms_mm':float(np.mean(rms)),'source_gains':{g:float(np.mean(v)) for g,v in groups.items()}}
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','cache','train','evaluate','summary']);p.add_argument('--pool',default='motion40');p.add_argument('--seed',type=int,default=11);p.add_argument('--steps',type=int,default=256);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--budgets',type=int,nargs='+',default=[64,256]);a=p.parse_args();{'plan':config_plan,'cache':lambda:cache_worker(a.rank,a.workers),'train':lambda:train(a.pool,a.seed,a.steps),'evaluate':lambda:evaluate(a.rank,a.workers,a.budgets),'summary':lambda:summarize(a.budgets)}[a.mode]()
