"""Offline train/validation diagnostics, not deployable TTT benchmark scores."""
from pathlib import Path
import argparse,copy,dataclasses,hashlib,json,math,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.paths import ProjectPaths
from motionttt.workflow import model_from_config
from motionttt.training.checkpoint import load_checkpoint
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.models.fast_weights import clone_fast_weights,relative_weight_distance
from motionttt.losses.observation_recovery import self_supervised_loss,RecoveryLossConfig,project_world,InvalidRecoveryTask
from motionttt.inference.adaptation import score_check
from motionttt.observations.pixel_occlusion import points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
from motionttt.runtime import sha256_file
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1')
OUT=ROOT/'assets/diagnostics/recovery_bottleneck_v1'
CONFIG=ROOT/'assets/runs/formal_recovery_v1/configs/meta.json'
CKPT=ROOT/'assets/runs/formal_recovery_v1/meta8_geometry_v2/checkpoint.pt'
INDEX=ROOT/'assets/preparation/formal_recovery_v1/episode_bank.json'
KEYS=('gate','value','out')
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.partial');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def init_plan():
 rows=[json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()];banks=json.loads(INDEX.read_text());lookup={r['clip_id']:r for r in rows};selected=[]
 for split,count in [('validation',16),('train',8)]:
  groups={}
  for r in rows:
   if r['split']==split:groups.setdefault(r['source_group'],[]).append(r)
  for group in sorted(groups,key=digest)[:count]:
   row=min(groups[group],key=lambda r:digest(r['clip_id']));selected.extend([b for b in banks if b['clip_id']==row['clip_id']])
 plan={'schema_version':1,'diagnostic_only':True,'test_split_accessed':False,'selection':'SHA-ordered source groups, one SHA-ordered clip per group; no metric selection','source_commit':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'manifest_sha256':sha256_file(DATA/'manifests/clips.jsonl'),'bank_index_sha256':sha256_file(INDEX),'config_path':str(CONFIG),'config_sha256':sha256_file(CONFIG),'checkpoint_path':str(CKPT),'checkpoint_sha256':sha256_file(CKPT),'jobs':[{**b,'source_group':lookup[b['clip_id']]['source_group'],'source_motion_id':lookup[b['clip_id']]['source_motion_id'],'row':lookup[b['clip_id']]} for b in selected],'variants':[{'name':n,'lr':lr,'steps':steps,'loss':loss,'oracle':oracle} for n,lr,steps,loss,oracle in [('self_lr1',1,3,'full',False),('self_lr10',10,3,'full',False),('self_lr100',100,3,'full',False),('self_10steps',1,10,'full',False),('mask_only',1,3,'mask',False),('no_motion',1,3,'no_motion',False),('absolute',1,3,'absolute',False),('oracle_normmatched_lr1',1,3,'full',True),('oracle_normmatched_lr10',10,3,'full',True),('oracle_normmatched_lr100',100,3,'full',True)]],'original_checkpoint_never_modified':True,'formal_test_scores_not_updated':True}
 write(OUT/'plan.json',plan);print(json.dumps({'jobs':len(selected),'clips':len({b['clip_id'] for b in selected}),'sources':len({lookup[b['clip_id']]['source_group'] for b in selected})}))
def grads(loss,W,retain=False):
 g=torch.autograd.grad(loss,tuple(W[k] for k in KEYS),retain_graph=retain,allow_unused=True)
 return {k:torch.zeros_like(W[k]) if v is None else v for k,v in zip(KEYS,g)}
def norm(g):return sum(v.square().sum() for v in g.values()).sqrt()
def cosine(a,b):
 na=norm(a);nb=norm(b)
 return None if float(na*nb)<1e-20 else float(sum((a[k]*b[k]).sum() for k in KEYS)/(na*nb))
def oracle_loss(pred,gt,region):
 if not bool(region.any()):return pred.centered_mesh.sum()*0
 return torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[region].mean()
def mean(mask,value):return float(value[mask].mean()) if bool(mask.any()) else None
def metrics(pred,gt,regions,base):
 err=torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)*1000;change=torch.linalg.vector_norm(pred.centered_mesh-base.centered_mesh,dim=-1)*1000
 return {**{k+'_pve_mm':mean(m,err) for k,m in regions.items()},**{k+'_change_mm':mean(m,change) for k,m in regions.items()},'max_change_mm':float(change.max()),'max_root_change_mm':float(torch.linalg.vector_norm(pred.root_world-base.root_world,dim=-1).max()*1000)}
def bundle(model,ep,W,W0,cfg):
 losses=[self_supervised_loss(model(s.task,W=W),ep.targets,ep.A,s.target_mask,W,W0,cfg) for s in ep.support]
 return torch.stack([x.total for x in losses]).mean(),{k:torch.stack([x.terms[k] for x in losses]).mean() for k in ['mask','motion','keep','trust']}
def parts_hist(mask,parts):
 cnt=torch.bincount(parts[None].expand_as(mask)[mask],minlength=7).float();return {'counts':cnt.cpu().tolist(),'fraction':(cnt/cnt.sum().clamp_min(1)).cpu().tolist()}
def worker(rank,workers,limit=None):
 torch.set_num_threads(2);torch.manual_seed(20261004);torch.cuda.set_device(0);device='cuda';plan=json.loads((OUT/'plan.json').read_text());assert sha256_file(CONFIG)==plan['config_sha256'] and sha256_file(CKPT)==plan['checkpoint_sha256'];cfg=json.loads(CONFIG.read_text());model=model_from_config(cfg,ProjectPaths.load(),torch.device(device));load_checkpoint(CKPT,model);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 before={k:v.detach().clone() for k,v in model.named_parameters()};parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device=device);base_cfg=RecoveryLossConfig(**cfg['recovery_loss']);jobs=plan['jobs'][rank::workers];jobs=jobs if limit is None else jobs[:limit]
 for job in jobs:
  dest=OUT/'cases'/job['task_id'];dest.mkdir(parents=True,exist_ok=True);resultfile=dest/'diagnostics.json'
  if resultfile.exists():continue
  started=time.perf_counter();assert job['split'] in ('train','validation');assert sha256_file(job['path'])==job['sha256'];ep,metadata=load_episode_bank(job['path'],device,job['metadata']);assert ep.labels is None;row=job['row'];assert sha256_file(row['labels'])==row['labels_sha256'];obs=load_observation_bundle(row['observations']);labels=load_motion_labels(row['labels'],obs.frame_ids).to(device);gt=labels.mesh_world-labels.root_world[:,None];W0=model.initial_fast_weights(detach=True)
  with torch.no_grad():base=model(ep.final_task,W=W0).detached();uv,_,legal=project_world(labels.mesh_world,ep.targets)
  rects=[FixedImageRectangle(**r) for r in metadata['pixel_plan']['deployment_rectangles']];erase=points_in_rectangles(uv,ep.targets.image_size,rects)&legal&labels.label_valid;valid=labels.label_valid&ep.targets.frame_valid[:,None];regions={'erased':erase,'H':ep.H&valid,'O':ep.O&valid,'all':valid};frames=torch.zeros(len(gt),dtype=torch.bool,device=device)
  interval=metadata['pixel_plan'].get('deployment_interval');bounds=[(interval['first_frame'],interval['stop_frame'])] if interval else [(r.first_frame,r.stop_frame) for r in rects]
  for first,stop in bounds:frames[max(0,first-3):min(len(gt),first+4)]=True;frames[max(0,stop-4):min(len(gt),stop+3)]=True
  regions['boundary']=valid&frames[:,None];erased_frames=torch.zeros_like(frames)
  for r in rects:erased_frames[r.first_frame:r.stop_frame]=True
  supports=[]
  for i,s in enumerate(ep.support):
   rr=metadata['pixel_plan']['tasks'][i]['pixel_rectangles'][-1];supporthist=parts_hist(s.target_mask,parts);targethist=parts_hist(erase,parts);aa=torch.tensor(supporthist['fraction']);bb=torch.tensor(targethist['fraction']);overlap=float(torch.minimum(aa,bb).sum())
   supports.append({'index':i,'target_points':int(s.target_mask.sum()),'support_rect':rr,'target_parts':supporthist,'part_histogram_overlap':overlap})
  record={'task_id':job['task_id'],'clip_id':job['clip_id'],'split':job['split'],'source_group':job['source_group'],'band':job['band'],'diagnostic_only':True,'labels_used_only_for_offline_diagnostics_and_explicit_oracle':True,'checkpoint_sha256':plan['checkpoint_sha256'],'bank_sha256':job['sha256'],'base_metrics':metrics(base,gt,regions,base),'coverage':{'erased_points':int(erase.sum()),'erased_fraction_within_interval':float(erase.sum()/valid[erased_frames].sum().clamp_min(1)),'H_points':int((ep.H&valid).sum()),'missing_all_point_frames':int((~ep.O.any(-1)&ep.targets.frame_valid).sum()),'erased_parts':parts_hist(erase,parts),'H_parts':parts_hist(ep.H&valid,parts),'support':supports},'model':{'fast_parameters':sum(w.numel() for w in W0.values()),'total_parameters':sum(p.numel() for p in model.parameters()),'output_gate':float(torch.sigmoid(model.output_gate_logit))},'variants':{}}
  if not ep.support:record['status']='no_support';write(resultfile,record);continue
  try:
   W=clone_fast_weights(W0,detach=True,requires_grad=True);loss,terms=bundle(model,ep,W,W0,base_cfg);gself=grads(loss,W,retain=True);component={k:grads(v,W,retain=True) for k,v in terms.items()};gh=grads(oracle_loss(model(ep.final_task,W=W),gt,regions['H']),W);ge=grads(oracle_loss(model(ep.final_task,W=W),gt,erase),W)
  except InvalidRecoveryTask as exc:record['status']='invalid_support';record['reason']=str(exc);write(resultfile,record);continue
  record['gradient']={'self_norm':float(norm(gself)),'H_norm':float(norm(gh)),'erased_norm':float(norm(ge)),'cosine_self_H':cosine(gself,gh),'cosine_self_erased':cosine(gself,ge),'component':{k:{'norm':float(norm(g)),'cosine_H':cosine(g,gh),'cosine_erased':cosine(g,ge)} for k,g in component.items()},'per_matrix':{k:{'gradient_norm':float(gself[k].norm()),'weight_norm':float(W0[k].norm())} for k in KEYS}}
  for var in plan['variants']:
   W=clone_fast_weights(W0,detach=True,requires_grad=True);rec=base_cfg
   if var['loss']=='mask':rec=dataclasses.replace(base_cfg,motion_weight=0,keep_weight=0,trust_weight=0)
   elif var['loss']=='no_motion':rec=dataclasses.replace(base_cfg,motion_weight=0)
   elif var['loss']=='absolute':rec=dataclasses.replace(base_cfg,projection_mode='absolute')
   trace=[];bestscore=score_check(model(ep.query_task,W=W0),ep.targets,ep.V,base_cfg,ep.A);initialscore=bestscore;visible0=score_check(base,ep.targets,ep.O,base_cfg,ep.O);beststep=0;selected=base;selectedmetrics=record['base_metrics'];failed=None
   for step in range(1,var['steps']+1):
    try:
     loss,term=bundle(model,ep,W,W0,rec);g=grads(loss,W)
     if var['oracle']:
      go=grads(oracle_loss(model(ep.final_task,W=W),gt,erase),W);factor=norm(g)/norm(go).clamp_min(1e-20);g={k:go[k]*factor for k in KEYS}
     gn=norm(g);scale=(1/gn.clamp_min(1e-12)).clamp(max=1);W={k:(W[k]-var['lr']*scale*g[k]).detach().requires_grad_(True) for k in KEYS}
     with torch.no_grad():
      pred=model(ep.final_task,W=W).detached();check=score_check(model(ep.query_task,W=W),ep.targets,ep.V,base_cfg,ep.A);visible=score_check(pred,ep.targets,ep.O,base_cfg,ep.O);mm=metrics(pred,gt,regions,base);guard=math.isfinite(visible) and visible<=visible0 and mm['max_root_change_mm']==0
      entry={'step':step,'self_loss':float(loss),'terms':{k:float(v) for k,v in term.items()},'gradient_norm':float(gn),'relative_weight_distance':float(relative_weight_distance(W,W0)),'relative_matrix_change':{k:float((W[k]-W0[k]).norm()/W0[k].norm()) for k in KEYS},'check_score':check if math.isfinite(check) else None,'visible_score':visible if math.isfinite(visible) else None,'guard_pass':guard,'metrics':mm};trace.append(entry)
      if step in (1,3) and guard and math.isfinite(check) and check<bestscore-1e-6:bestscore=check;beststep=step;selected=pred;selectedmetrics=mm
    except (InvalidRecoveryTask,FloatingPointError) as exc:failed=str(exc);break
   v={'oracle_uses_3d_labels':var['oracle'],'trace':trace,'selected_step':beststep,'selected_metrics':selectedmetrics,'initial_check_score':initialscore if math.isfinite(initialscore) else None,'failure':failed}
   record['variants'][var['name']]=v
   if trace:
    np.savez_compressed(dest/(var['name']+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy(),selected_centered_mesh=selected.centered_mesh.cpu().numpy())
  np.savez_compressed(dest/'static.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),gt_root_world=labels.root_world.cpu().numpy(),erased_mask=erase.cpu().numpy(),H=ep.H.cpu().numpy(),O=ep.O.cpu().numpy());record['status']='complete';record['seconds']=time.perf_counter()-started;record['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/2**30;write(resultfile,record);print(json.dumps({'task':job['task_id'],'seconds':record['seconds'],'cos':record['gradient']['cosine_self_erased'],'erased_points':int(erase.sum())}),flush=True)
  if any(not torch.equal(p,before[n]) for n,p in model.named_parameters()):raise ValueError('Diagnostic mutated checkpoint model')
  del ep,labels,obs,W
 write(OUT/f'worker_{rank}_status.json',{'completed':True,'jobs':len(jobs),'test_split_accessed':False,'checkpoint_unchanged':sha256_file(CKPT)==plan['checkpoint_sha256']})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);a=p.parse_args();init_plan() if a.mode=='plan' else worker(a.rank,a.workers,a.limit)
