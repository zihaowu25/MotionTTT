"""Registered B1 static and M1 full second-order geometry-meta training."""
from pathlib import Path
import sys,json,time,argparse,fcntl,traceback,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write,gate
from paper_unavailable import unavailable
from motionttt.runtime import sha256_file
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.ttt.engine import adapt,final_training_prediction
from motionttt.ttt.geometry import InvalidObservationGeometry
from motionttt.tracking.experiment_log import ExperimentLogger

def load_inputs(row,device='cuda'):
 assert sha256_file(row['bank'])==row['bank_sha256'] and sha256_file(row['cache'])==row['cache_sha256']
 ep,_=load_episode_bank(row['bank'],device);state=torch.load(row['cache'],map_location=device,weights_only=True)
 assert state['contains_labels'] is False and state['bank_sha256']==row['bank_sha256']
 return ep,state['caches']

def offline_targets(row,ep,label_manifest):
 label=label_manifest[row['job']['row']['candidate_id']];assert label['split']=='train';assert sha256_file(label['labels'])==label['labels_sha256']
 lab=load_motion_labels(label['labels'],ep.targets.frame_ids.cpu()).to('cuda')
 valid=lab.label_valid&ep.targets.frame_valid[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets)
 mask=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&valid
 return lab.mesh_world-lab.root_world[:,None],mask

def training_config():
 gate();cfg={'version':'final-ttt-v2','retained_no_update_policy':'M1 illegal/empty support and either-mode empty offline targets retain presentation without optimizer step; B1 uses valid offline targets','steps':1024,'seeds':[11,29,47],'inner_steps':3,'inner_lr':.006968142606265848,'outer_lr':3e-4,'clip_gradient':1.,'rank':96,'basis_seed':20261005,'chunk_size':2,'precision':'FP32','sampling_steps':50,'full_second_order':True,'fast_initialization':'zero per video','checkpoint_rule':'1024 last; 256 curve only','plan_sha256':sha256_file(OUT/'preparation_plan.json'),'source_files':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),*sorted((ROOT/'motionttt/ttt').glob('*.py'))]}}
 return cfg

def sample_order(rows,seed,steps):
 groups={}
 for i,row in enumerate(rows):
  j=row['job'];groups.setdefault(j['source_group'],{}).setdefault(j['row']['source_motion_id'],{}).setdefault(j['part'],[]).append(i)
 rng=np.random.default_rng(seed);sources=sorted(groups);order=[]
 for _ in range(steps):
  sg=sources[int(rng.integers(len(sources)))];motions=sorted(groups[sg]);motion=motions[int(rng.integers(len(motions)))];part=['arm','leg'][int(rng.integers(2))]
  choices=groups[sg][motion].get(part)
  if not choices:raise ValueError('Training part pairing incomplete')
  order.append(choices[int(rng.integers(len(choices)))])
 return order

def train(mode,seed,smoke=False):
 cfg=training_config();directory=OUT/'training'/f'{mode}_seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
 with (directory/'training.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  final=directory/'training.json'
  if final.exists() and not smoke:assert json.loads(final.read_text())['complete'];return
  torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  provider_cfg=json.loads((OUT/'frontend_provider_config.json').read_text());a=DiffusionAdapter(provider_from_config(provider_cfg,ProjectPaths.load(),torch.device('cuda')),rank=cfg['rank'],seed=cfg['basis_seed'])
  initial=a.basis.clone();static=torch.nn.Parameter(a.initial_weight().detach())
  if mode=='M1':a.basis=torch.nn.Parameter(a.basis.clone());params=[a.basis]
  elif mode=='B1':params=[static]
  else:raise ValueError(mode)
  opt=torch.optim.Adam(params,lr=cfg['outer_lr']);rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']=='train']
  failures=[r for r in rows if r['status'] not in ('ready','fallback') and not unavailable(r)];assert not failures,'Resolve training input failures, do not drop them'
  if not smoke:
   status=json.loads((OUT/'preparation_status.json').read_text());assert status['completed']==status['requested'];review=json.loads((OUT/'visual_audit/review.json').read_text());assert review['approved'] and review['actual_image_inspection'];assert review['index_sha256']==sha256_file(OUT/'episode_index.json');assert review['plan_sha256']==cfg['plan_sha256'];assert all(sha256_file(s['path'])==s['sha256'] for s in review['sheets'])
  assert rows;labels=json.loads((OUT/'offline_labels.json').read_text());count=1 if smoke else cfg['steps'];order=sample_order(rows,seed,cfg['steps']);order_sha=hashlib.sha256(json.dumps(order).encode()).hexdigest();bank_sha={r['job']['id']:r.get('bank_sha256') for r in rows};trace=[];begin=0
  latest=directory/'resume.pt'
  if latest.exists() and not smoke:
   assert sha256_file(latest)==json.loads(latest.with_suffix('.json').read_text())['sha256'];ck=torch.load(latest,map_location='cuda',weights_only=True);assert ck['config']==cfg and ck['bank_sha256']==bank_sha and ck['order_sha256']==order_sha
   a.basis.copy_(ck['basis']) if mode=='B1' else a.basis.data.copy_(ck['basis']);static.data.copy_(ck['weight']);opt.load_state_dict(ck['optimizer']);trace=ck['trace'];begin=ck['step'];torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
  frozen={k:v.detach().clone() for k,v in a.provider.model.ws_model.named_parameters()};start=time.perf_counter();logger=None
  if not smoke:
   try:logger=ExperimentLogger(directory,cfg,mode='online',project='MotionTTT',entity='zihao-wu',run_id=f'paper-ttt-v2-{mode}-{seed}')
   except Exception as exc:
    write(directory/'wandb_failure.json',{'exception_type':type(exc).__name__,'local_logging':True});logger=ExperimentLogger(directory,cfg,mode='offline',project='MotionTTT',entity='zihao-wu',run_id=f'paper-ttt-v2-{mode}-{seed}')
  for step in range(begin,count):
   row=rows[order[step]]
   if unavailable(row):
    ep=cache=gt=mask=prediction=None;loss=None;fast=a.initial_weight();reason='Unavailable frontend: '+row['reason'];inner_trace=[];norm=0.;updated=False;opt.zero_grad(set_to_none=True)
   else:
    ep,cache=load_inputs(row);gt,mask=offline_targets(row,ep,labels)
    reason=None;inner_trace=[];opt.zero_grad(set_to_none=True)
    if not mask.any():reason='No independently labeled deployment-hidden points'
    if mode=='M1' and reason is None:
     try:fast,inner_trace=adapt(a,cache,ep,meta=True,chunk_size=cfg['chunk_size'])
     except InvalidObservationGeometry as exc:reason=str(exc)
    elif mode=='B1':fast=static
    if reason is not None:
     # Keep the presentation in the registered sampling order. In particular,
     # Adam must not apply momentum to a meta basis when no legal update exists.
     fast=a.initial_weight() if mode=='M1' else static
     prediction,_=a.generate(cache['final'],fast.detach());loss=(torch.sqrt((prediction.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean() if mask.any() else None;norm=0.;updated=False
    else:
     prediction=final_training_prediction(a,cache['final'],fast);loss=(torch.sqrt((prediction.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean();loss.backward()
     if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):raise FloatingPointError('Missing/nonfinite outer gradient')
     norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['clip_gradient']));opt.step();updated=True
     if any(not torch.isfinite(p).all() for p in params):raise FloatingPointError('Nonfinite trained parameter')
   record={'step':step+1,'condition_id':row['job']['id'],'loss_m':float(loss.detach()) if loss is not None else None,'outer_gradient_norm':norm,'outer_updated':updated,'retained_no_update_reason':reason,'fast_weight_norm':float(fast.detach().norm()),'basis_relative_change':float((a.basis.detach()-initial).norm()/initial.norm()),'seconds':time.perf_counter()-start,'inner':inner_trace};trace.append(record)
   if logger:logger.log({k:v for k,v in record.items() if k not in ('condition_id','inner','retained_no_update_reason') and v is not None},step+1)
   if smoke or (step+1)%8==0:print(mode,seed,record['step'],record['loss_m'],round(record['seconds'],1),flush=True)
   del ep,cache,gt,mask,prediction,loss,fast
   if not smoke and ((step+1)%32==0 or step+1 in (256,1024)):
    state={'basis':a.basis.detach().cpu(),'weight':static.detach().cpu(),'optimizer':opt.state_dict(),'step':step+1,'seed':seed,'mode':mode,'config':cfg,'bank_sha256':bank_sha,'order_sha256':order_sha,'trace':trace,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()};tmp=directory/'resume.partial';torch.save(state,tmp);tmp.replace(latest);write(latest.with_suffix('.json'),{'sha256':sha256_file(latest),'step':step+1})
    if step+1 in (256,1024):
     cp=directory/f'step_{step+1:04d}.pt';torch.save(state,cp);write(cp.with_suffix('.json'),{'sha256':sha256_file(cp),'step':step+1})
  assert all(torch.equal(v,frozen[k]) for k,v in a.provider.model.ws_model.named_parameters())
  if logger:logger.close()
  write(directory/('smoke.json' if smoke else 'training.json'),{'complete':True,'mode':mode,'seed':seed,'steps':count,'optimizer_updates':sum(bool(r['outer_updated']) for r in trace),'retained_no_update_presentations':sum(not r['outer_updated'] for r in trace),'seconds':time.perf_counter()-start,'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_backbone_unchanged':True,'full_second_order':mode=='M1','train_conditions':len(rows),'train_sources':len({r['job']['source_group'] for r in rows}),'train_motions':len({r['job']['row']['source_motion_id'] for r in rows}),'trace':trace,'final_checkpoint_sha256':None if smoke else sha256_file(directory/'step_1024.pt')});a.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['B1','M1']);p.add_argument('--seed',type=int,default=11);p.add_argument('--smoke',action='store_true');x=p.parse_args()
 try:train(x.mode,x.seed,x.smoke)
 except BaseException:
  write(OUT/'training'/f'{x.mode}_seed_{x.seed}'/'error.json',{'traceback':traceback.format_exc(),'smoke':x.smoke});raise
