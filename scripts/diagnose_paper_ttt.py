"""Development-only geometric mechanism and capacity/support/path diagnostics.

3D annotations are confined to this offline entry point and never to deployment.
"""
from pathlib import Path
import sys,json,argparse,time,dataclasses,hashlib,math
from contextlib import contextmanager
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write,gate
from paper_unavailable import unavailable
from motionttt.runtime import sha256_file
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.contracts import MotionPrediction
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.engine import final_training_prediction,INNER_LR
import motionttt.ttt.geometry as geometry
DEST=OUT/'diagnostics'
VARIANTS=['primary_rank96','nested_rank16','nested_rank96','nested_rank192','support1','replay']

def adapter():
 torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((OUT/'frontend_provider_config.json').read_text());return DiffusionAdapter(provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda')))

def selection(split):
 rows=json.loads((OUT/'episode_index.json').read_text());groups={}
 for r in rows:
  if (r['job']['split']=='train') != (split=='train'):continue
  if r['status']=='input_failure':assert unavailable(r)
  key=(r['job']['source_group'],) if split=='train' else (r['job']['source_group'],r['job']['part'])
  groups.setdefault(key,[]).append(r)
 return [min(v,key=lambda r:hashlib.sha256(r['job']['id'].encode()).hexdigest()) for _,v in sorted(groups.items())]

def configure(a,ep,variant):
 rank=int(variant.rsplit('rank',1)[1]) if 'rank' in variant else 96
 seed=torch.Generator(device='cpu').manual_seed(20261005)
 width=192 if variant.startswith('nested') else 96
 a.rank=rank;a.basis=torch.linalg.qr(torch.randn(512,width,generator=seed),mode='reduced').Q[:,:rank].to('cuda')
 return dataclasses.replace(ep,support=ep.support[:1]) if variant=='support1' else ep

def loss(a,cache,ep,w,mode='similarity',variant='primary_rank96'):
 if variant!='replay':return geometry.recovery_loss(a,cache,ep,w,mode,2)
 if not ep.support:raise geometry.InvalidObservationGeometry('No support observations')
 values=[];details=[]
 for i,s in enumerate(ep.support):
  cc=cache[f'support_{i}'];root=torch.einsum('n,tnc->tc',cc['root_weights'],cc['baseline_mesh']);steps=torch.cat([torch.zeros_like(root[:1]),root[1:]-root[:-1]])
  for k in range(len(cc['trajectory'])):
   p=a.replay(cc,w,k);p=MotionPrediction(p.centered_mesh,steps,root,p.centered_mesh+root[:,None],None);value,detail=geometry.recovery_residual(p,ep.targets,s.task.context.allowed,s.target_mask,mode);values.append(value);details.append(detail)
 return torch.stack(values).mean(),details

def gradient(a,cache,ep,mode='similarity',variant='primary_rank96'):
 w=a.initial_weight();value,detail=loss(a,cache,ep,w,mode,variant);g=torch.autograd.grad(value,w)[0]
 if not torch.isfinite(g).all():raise geometry.InvalidObservationGeometry('Nonfinite diagnostic gradient')
 return g.detach(),float(value.detach()),detail

def calibrate():
 gate();a=adapter();records=[]
 for row in selection('train'):
  entry={'condition_id':row['job']['id'],'source_group':row['job']['source_group'],'gradients':{}}
  if unavailable(row):
   entry['input_unavailable']=True
   for variant in VARIANTS:
    for mode in (['full2d','translation','similarity'] if variant=='primary_rank96' else ['similarity']):entry['gradients'][variant+':'+mode]={'norm':None,'status':'unavailable','reason':row['reason']}
   records.append(entry);write(DEST/'calibration_progress.json',records);continue
  ep,cache=load_inputs(row)
  for variant in VARIANTS:
   episode=configure(a,ep,variant)
   for mode in (['full2d','translation','similarity'] if variant=='primary_rank96' else ['similarity']):
    key=variant+':'+mode
    try:g,_,_=gradient(a,cache,episode,mode,variant);entry['gradients'][key]={'norm':float(g.norm()),'status':'complete'}
    except geometry.InvalidObservationGeometry as exc:entry['gradients'][key]={'norm':None,'status':'fallback','reason':str(exc)}
  records.append(entry);write(DEST/'calibration_progress.json',records);print('gradient calibration',len(records),flush=True)
 medians={}
 for key in records[0]['gradients']:
  norms=[r['gradients'][key]['norm'] for r in records if r['gradients'][key]['norm'] is not None and r['gradients'][key]['norm']>0];medians[key]=float(np.median(norms)) if norms else None
 target=medians['primary_rank96:similarity'];assert target is not None
 factors={k:target/v if v is not None else None for k,v in medians.items()}
 write(DEST/'calibration.json',{'selection_split':'train','source_count':len(records),'gradient_medians':medians,'fixed_normalization_factors':factors,'target_median':target,'labels_read':False,'records_sha256':sha256_file(DEST/'calibration_progress.json'),'index_sha256':sha256_file(OUT/'episode_index.json'),'no_development_or_test_norm_tuning':True});a.close()

@contextmanager
def nuisance(spec):
 original=geometry.project_world
 def project(mesh,targets):
  kind,magnitude,ramp=spec;phase=torch.linspace(0,1,len(mesh),device=mesh.device) if ramp else torch.ones(len(mesh),device=mesh.device)
  if kind=='rotation':
   angle=phase*math.radians(magnitude);R=torch.zeros(len(mesh),3,3,device=mesh.device);R[:,0,0]=angle.cos();R[:,0,2]=angle.sin();R[:,1,1]=1;R[:,2,0]=-angle.sin();R[:,2,2]=angle.cos();T=targets.T_camera_from_world.clone();T[:,:3,:3]=R@T[:,:3,:3];T[:,:3,3]=(R@T[:,:3,3,None])[...,0];return original(mesh,dataclasses.replace(targets,T_camera_from_world=T))
  uv,depth,legal=original(mesh,targets);size=targets.image_size[:,None,:]
  if kind=='shift':uv=uv+size*(phase*magnitude)[:,None,None]
  elif kind=='scale':scale=1+phase*(magnitude-1);uv=(uv-size*.5)*scale[:,None,None]+size*.5
  # Shift/scale are algebraic projection nuisances on a fixed target domain,
  # not physically re-extracted cameras. Rotation recomputes legality.
  return uv,depth,legal
 geometry.project_world=project
 try:yield
 finally:geometry.project_world=original

def reference(row,ep,labels):
 r=labels[row['job']['row']['candidate_id']];assert r['split']!='train' and sha256_file(r['labels'])==r['labels_sha256'];lab=load_motion_labels(r['labels'],ep.targets.frame_ids.cpu()).to('cuda');uv,_,legal=geometry.project_world(lab.mesh_world,ep.targets);mask=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&lab.label_valid&ep.targets.frame_valid[:,None];return lab.mesh_world-lab.root_world[:,None],mask

def pve(pred,gt,mask):return float(torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[mask].mean()*1000) if mask.any() else None

def cosine(a,b):
 den=float(a.norm()*b.norm());return float((a.flatten()@b.flatten())/den) if den>1e-12 else None

def diagnose(rank,workers,smoke=False):
 gate();a=adapter();cal=json.loads((DEST/'calibration.json').read_text()) if not smoke else {'fixed_normalization_factors':{v+':'+m:1. for v in VARIANTS for m in ['full2d','translation','similarity']}};labels=json.loads((OUT/'offline_labels.json').read_text());rows=selection('development')[rank::workers]
 if smoke:rows=next(([r] for r in rows if r['status']=='ready'),rows[:1])
 specs=[('identity',0,False)]+[('shift',x,ramp) for x in [.02,.05,.10] for ramp in [False,True]]+[('scale',x,ramp) for x in [.8,1.2] for ramp in [False,True]]+[('rotation',x,ramp) for x in [5.,10.] for ramp in [False,True]]
 if smoke:specs=[('identity',0,False),('shift',.1,True)]
 for row in rows:
  path=DEST/('smoke' if smoke else 'cases')/(row['job']['id']+'.json')
  if path.exists():assert json.loads(path.read_text())['complete'];continue
  if unavailable(row):write(path,{'id':row['job']['id'],'source_group':row['job']['source_group'],'part':row['job']['part'],'input_unavailable':True,'reason':row['reason'],'baseline_hidden_pve_mm':None,'E2':[],'E4':[],'complete':True,'formal_TTT_score':False});continue
  start=time.perf_counter();ep,cache=load_inputs(row);configure(a,ep,'primary_rank96');gt,mask=reference(row,ep,labels);base,_=a.generate(cache['final'],a.initial_weight());baseline=pve(base,gt,mask);record={'id':row['job']['id'],'source_group':row['job']['source_group'],'part':row['job']['part'],'split':row['job']['split'],'bank_sha256':row['bank_sha256'],'baseline_hidden_pve_mm':baseline,'diagnostic_3D_labels_read':True,'formal_TTT_score':False,'E2':[],'E4':[],'complete':False}
  gh=None
  if mask.any():
   w=a.initial_weight();p=final_training_prediction(a,cache['final'],w);outer=torch.linalg.vector_norm(p.centered_mesh-gt,dim=-1)[mask].mean();gh=torch.autograd.grad(outer,w)[0].detach();del p,outer,w
  original_grad={}
  for mode in ['full2d','translation','similarity']:
   for spec in specs:
    item={'mode':mode,'nuisance':list(spec),'steps':1,'calibration_factor':cal['fixed_normalization_factors']['primary_rank96:'+mode]}
    try:
     with nuisance(spec):g,value,detail=gradient(a,cache,ep,mode)
     if spec[0]=='identity':original_grad[mode]=g
     item.update(loss=value,gradient_norm=float(g.norm()),gradient_cosine_3D=cosine(g,gh) if gh is not None else None,gradient_relative_change=float((g-original_grad[mode]).norm()/original_grad[mode].norm().clamp_min(1e-12)) if mode in original_grad else None,gradient_cosine_reference=cosine(g,original_grad[mode]) if mode in original_grad else None,fit=detail,status='complete')
     for label,factor in [('raw',1.),('train_normalized',item['calibration_factor'])]:
      if factor is None:item[label+'_hidden_pve_mm']=None;continue
      pred,_=a.generate(cache['final'],-INNER_LR*g*factor);assert torch.equal(pred.root_world,base.root_world);item[label+'_hidden_pve_mm']=pve(pred,gt,mask);item[label+'_output_rms_mm']=float(torch.sqrt((pred.centered_mesh-base.centered_mesh).square().mean())*1000)
    except geometry.InvalidObservationGeometry as exc:item.update(status='fallback',reason=str(exc),raw_hidden_pve_mm=baseline,train_normalized_hidden_pve_mm=baseline)
    record['E2'].append(item);print('mechanism',row['job']['id'],mode,spec,flush=True)
  for variant in VARIANTS:
   episode=configure(a,ep,variant);factor=cal['fixed_normalization_factors'][variant+':similarity']
   for label,scale in [('raw',1.),('train_normalized',factor)]:
    item={'variant':variant,'normalization':label,'calibration_factor':scale,'fast_parameters':512*a.rank,'support_tasks':len(episode.support),'support_target_points':[int(s.target_mask.sum()) for s in episode.support],'steps':3};w=a.initial_weight();trace=[];t0=time.perf_counter()
    try:
     if scale is None:raise geometry.InvalidObservationGeometry('No valid train-only gradient calibration')
     for step in range(3):
      value,detail=loss(a,cache,episode,w,variant=variant);g=torch.autograd.grad(value,w)[0]
      if not torch.isfinite(g).all():raise geometry.InvalidObservationGeometry('Nonfinite fast gradient')
      trace.append({'loss':float(value.detach()),'gradient_norm':float(g.detach().norm()),'fit':detail});w=(w-INNER_LR*scale*g).detach().requires_grad_(True)
     pred,_=a.generate(cache['final'],w);assert torch.equal(pred.root_world,base.root_world);item.update(status='complete',hidden_pve_mm=pve(pred,gt,mask),output_rms_mm=float(torch.sqrt((pred.centered_mesh-base.centered_mesh).square().mean())*1000),trace=trace)
    except geometry.InvalidObservationGeometry as exc:item.update(status='fallback',reason=str(exc),hidden_pve_mm=baseline,trace=trace)
    item['seconds']=time.perf_counter()-t0;record['E4'].append(item)
  record.update(complete=True,seconds=time.perf_counter()-start,calibration_sha256=None if smoke else sha256_file(DEST/'calibration.json'),peak_memory_gib=torch.cuda.max_memory_allocated()/2**30);write(path,record);print('diagnostic case complete',row['job']['id'],flush=True)
 a.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibrate','diagnose']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=3);p.add_argument('--smoke',action='store_true');x=p.parse_args();calibrate() if x.mode=='calibrate' else diagnose(x.rank,x.workers,x.smoke)
