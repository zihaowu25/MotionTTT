"""E1/E2 offline diagnostic runner. GT objectives are explicit nondeployable controls."""
from pathlib import Path
import argparse,dataclasses,json,sys,time,math
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from prepare_observation_adaptation import OUT
from motionttt.diagnostics.observation import common_loss,recovery_loss,pseudo_loss,weight_grads,weight_norm,budget_step,state_prediction,rms_change,geometry_change
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.workflow import model_from_config
from motionttt.paths import ProjectPaths
from motionttt.training.checkpoint import load_checkpoint
from motionttt.models.fast_weights import clone_fast_weights,relative_weight_distance
from motionttt.losses.observation_recovery import RecoveryLossConfig,project_world,normalized_projection
from motionttt.inference.adaptation import score_check
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.runtime import sha256_file

def teacher_info(ep,r):
 assert sha256_file(r['teacher_path'])==r['teacher_sha256']
 with np.load(r['teacher_path'],allow_pickle=False) as z:ensemble=torch.as_tensor(z['centered_mesh'],device=ep.H.device)
 mean=ensemble.mean(0).detach();sigma=torch.linalg.vector_norm(ensemble-mean,dim=-1).mean(0).detach()
 from motionttt.contracts import MotionPrediction
 prop=ep.query_task.proposal;roots=prop.root_world();pred=MotionPrediction(mean,prop.root_step,roots,mean+roots[:,None],None)
 uv,_,legal=normalized_projection(pred,ep.targets);res=torch.linalg.vector_norm(uv-ep.targets.uv/ep.targets.image_size[:,None],dim=-1).detach();return mean,sigma,res,legal

def calibrate():
 torch.set_num_threads(2);rows=json.loads((OUT/'episode_index.json').read_text());ss=[];rr=[];counts=0
 for r in rows:
  if r['job']['split']!='train':continue
  ep,_=load_episode_bank(r['path'],'cuda',r['metadata']);_,sigma,res,legal=teacher_info(ep,r);S=torch.stack([s.target_mask for s in ep.support]).any(0)&legal
  ss.append(sigma[S].cpu().numpy());rr.append(res[S].cpu().numpy());counts+=1
 if not ss:raise ValueError('No train tasks for calibration')
 thresholds={'stability_m':float(np.median(np.concatenate(ss))),'projection_normalized':float(np.median(np.concatenate(rr))),'rule':'joint <= train pooled median sigma and projection residual; no GT','train_conditions':counts,'index_sha256':sha256_file(OUT/'episode_index.json'),'pseudo_gradient_scale':'per-update detached normalization to current self-gradient norm; equal direction magnitude, not raw loss units'}
 d.write(OUT/'teacher_thresholds.json',thresholds);print(thresholds)

def audit_gate():
 binding=json.loads((OUT/'execution_binding.json').read_text())
 for relative,digest in binding['source_files'].items():assert sha256_file(ROOT/relative)==digest,('Source changed after binding',relative)
 p=OUT/'visual_audit/review.json'
 if not p.exists():raise ValueError('Actual E0 visual approval missing')
 review=json.loads(p.read_text());assert review['approved'] is True and review['plan_sha256']==sha256_file(OUT/'preparation_plan.json')
 rows=json.loads((OUT/'episode_index.json').read_text());assert set(review['conditions'])=={r['job']['id'] for r in rows}
 assert len(review['sheets'])==len(rows) and {s['condition_id'] for s in review['sheets']}=={r['job']['id'] for r in rows}
 for s in review['sheets']:assert sha256_file(s['sheet_path'])==s['sheet_sha256']
 for r in rows:
  assert sha256_file(r['path'])==r['sha256']
  meta=r['metadata']
  for name in ('deployment','check'):assert sha256_file(meta[name+'_mask_path'])==meta[name+'_mask_file_sha256']
  for s in meta['support']:assert sha256_file(s['mask_path'])==s['mask_file_sha256']
  assert sha256_file(r['teacher_path'])==r['teacher_sha256']
 return review

def worker(rank,workers,limit):
 audit_gate();torch.set_num_threads(2);torch.manual_seed(20261004);cfg=json.loads(d.CONFIG.read_text());p=json.loads((OUT/'preparation_plan.json').read_text());assert sha256_file(d.CKPT)==p['checkpoint_sha256'];model=model_from_config(cfg,ProjectPaths.load(),torch.device('cuda'));load_checkpoint(d.CKPT,model);model.eval()
 for param in model.parameters():param.requires_grad_(False)
 original={k:v.detach().clone() for k,v in model.named_parameters()};rec=RecoveryLossConfig(**cfg['recovery_loss']);rows=json.loads((OUT/'episode_index.json').read_text());threshold=json.loads((OUT/'teacher_thresholds.json').read_text());assert threshold['index_sha256']==sha256_file(OUT/'episode_index.json');jobs=rows[rank::workers];jobs=jobs if limit is None else jobs[:limit]
 for r in jobs:
  job=r['job'];dest=OUT/'cases'/job['id'];dest.mkdir(parents=True,exist_ok=True)
  if (dest/'diagnostics.json').exists():continue
  started=time.perf_counter();assert sha256_file(r['path'])==r['sha256'];ep,_=load_episode_bank(r['path'],'cuda',r['metadata']);assert ep.labels is None and job['split'] in ('train','validation');obs=load_observation_bundle(job['row']['observations']);lab=load_motion_labels(job['row']['labels'],obs.frame_ids).to('cuda');assert sha256_file(job['row']['labels'])==job['row']['labels_sha256'];gt=lab.mesh_world-lab.root_world[:,None];valid=lab.label_valid&ep.targets.frame_valid[:,None];gtuv,_,legal=project_world(lab.mesh_world,ep.targets);erased=points_in_raster(gtuv,load_mask(r['metadata']['deployment_mask_path']))&legal&valid;regions={'erased':erased,'H':ep.H&valid,'O':ep.O&valid,'all':valid};W0=model.initial_fast_weights(detach=True)
  with torch.no_grad():base=model(ep.final_task,W=W0).detached();qbase=model(ep.query_task,W=W0).detached()
  with torch.no_grad():
   adjacent=torch.cdist(base.centered_mesh[0],base.centered_mesh[0]).topk(7,largest=False).indices[:,1:];edges=torch.stack([torch.arange(len(adjacent),device='cuda')[:,None].expand_as(adjacent).flatten(),adjacent.flatten()],dim=-1)
  mean,sigma,res,tlegal=teacher_info(ep,r);filtermask=(sigma<=threshold['stability_m'])&(res<=threshold['projection_normalized'])&tlegal;S=[s.target_mask for s in ep.support];Sf=[s&filtermask for s in S];record={'condition_id':job['id'],'clip_id':job['clip_id'],'source_group':job['source_group'],'split':job['split'],'part':job['part'],'duration':job['duration'],'base_metrics':d.metrics(base,gt,regions,base),'bank_sha256':r['sha256'],'labels_read_only_offline':True,'test_accessed':False,'teacher':{'raw_S_error_mm':float(torch.cat([torch.linalg.vector_norm(mean-gt,dim=-1)[s&valid] for s in S]).mean()*1000),'filtered_S_error_mm':float(torch.cat([torch.linalg.vector_norm(mean-gt,dim=-1)[s&valid] for s in Sf]).mean()*1000) if any(bool(s.any()) for s in Sf) else None,'unfiltered_points':sum(int(s.sum()) for s in S),'filtered_points':sum(int(s.sum()) for s in Sf),'sigma_median_mm':float(sigma[torch.stack(S).any(0)].median()*1000)},'variants':{}}
  np.savez_compressed(dest/'static.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy())
  # No update baseline: actual existing guided frozen DuoMo and same static network.
  from motionttt.contracts import MotionPrediction
  prop=ep.final_task.proposal;roots=prop.root_world();frozen=MotionPrediction(prop.centered_mesh,prop.root_step,roots,prop.centered_mesh+roots[:,None],None);record['frozen_metrics']=d.metrics(frozen,gt,regions,base)
  variants=['visible_state','visible_weights','recovery_2d','pseudo_unfiltered','pseudo_filtered','GT_S3D','GT_H3D','current_lr1']
  for name in variants:
   for steps in p['steps']:
    for budget_mm in ([0.] if name=='current_lr1' else p['output_budget_mm']):
     W={'delta':torch.zeros_like(base.centered_mesh,requires_grad=True)} if name=='visible_state' else clone_fast_weights(W0,detach=True,requires_grad=True)
     def predict(w,query=False):
      if name=='visible_state':return state_prediction(qbase if query else base,w['delta'],ep.query_task if query else ep.final_task,model.config.pose_bound)
      return model(ep.query_task if query else ep.final_task,W=w)
     trace=[];gcos=None;failure=None;torch.cuda.synchronize();t0=time.perf_counter();prev=base;update_seconds=0.
     for step in range(1,steps+1):
      torch.cuda.synchronize();direction_start=time.perf_counter()
      if name.startswith('visible_'):
       loss,terms=common_loss(predict(W,True),qbase,ep,rec);g=weight_grads(loss,W)
      else:
       loss=recovery_loss(model,ep,W,W0,rec);gself=weight_grads(loss,W);g=gself;terms={'recovery':loss}
       if name in ('pseudo_unfiltered','pseudo_filtered','GT_S3D'):
        target=gt if name=='GT_S3D' else mean;masks=Sf if name=='pseudo_filtered' else S
        extra=pseudo_loss(model,ep,W,target,masks);gx=weight_grads(extra,W);factor=(weight_norm(gself)/weight_norm(gx).clamp_min(1e-20)).detach();g={k:gself[k]+gx[k]*factor for k in W};terms['pose_target']=extra
       elif name=='GT_H3D':
        extra=d.oracle_loss(predict(W),gt,regions['erased']);gx=weight_grads(extra,W);factor=(weight_norm(gself)/weight_norm(gx).clamp_min(1e-20)).detach();g={k:gx[k]*factor for k in W};terms['GT_hidden_diagnostic']=extra
      torch.cuda.synchronize();direction_seconds=time.perf_counter()-direction_start
      if step==1:
       gh=weight_grads(d.oracle_loss(predict(W),gt,regions['erased']),W);gcos=None if float(weight_norm(g)*weight_norm(gh))<1e-20 else float(sum((g[k]*gh[k]).sum() for k in W)/(weight_norm(g)*weight_norm(gh)))
      torch.cuda.synchronize();budget_start=time.perf_counter()
      if name=='current_lr1':
       gn=weight_norm(g);scale=(1/gn.clamp_min(1e-12)).clamp(max=1);W={k:(W[k]-scale*g[k]).detach().requires_grad_(True) for k in W};update={'step_scale':float(scale),'gradient_norm':float(gn)}
      else:W,update=budget_step(W,g,lambda w:predict(w),prev,base,budget_mm/1000,steps)
      with torch.no_grad():
       pred=predict(W).detached();torch.cuda.synchronize();update_seconds+=direction_seconds+time.perf_counter()-budget_start;query=predict(W,True).detached();check=score_check(query,ep.targets,ep.V,rec,ep.A);visible=score_check(pred,ep.targets,ep.O,rec,ep.O);post_loss=float(common_loss(query,qbase,ep,rec)[0]) if name.startswith('visible_') else float(recovery_loss(model,ep,W,W0,rec));mm=d.metrics(pred,gt,regions,base);trace.append({'step':step,'loss_before':float(loss),'self_loss_after':post_loss,'visible_score':visible if math.isfinite(visible) else None,'terms':{k:float(v) for k,v in terms.items()},'check_score':check if math.isfinite(check) else None,'rms_change_mm':float(rms_change(pred,base)*1000),'max_root_change_mm':mm['max_root_change_mm'],**update,'metrics':mm,'deformation':geometry_change(pred,base,edges,ep.targets.timestamps)});prev=pred
     torch.cuda.synchronize();seconds=time.perf_counter()-t0;key=f'{name}_{steps}steps_{budget_mm:g}mm';record['variants'][key]={'method':name,'steps':steps,'budget_mm':budget_mm,'oracle_uses_3d_labels':name.startswith('GT_'),'initial_cosine_erased_3d':gcos,'trace':trace,'seconds_including_diagnostics':seconds,'update_seconds':update_seconds,'seconds':seconds,'final_metrics':trace[-1]['metrics']};np.savez_compressed(dest/(key+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  record['seconds']=time.perf_counter()-started;record['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/2**30;record['status']='complete';d.write(dest/'diagnostics.json',record);print(json.dumps({'case':job['id'],'seconds':record['seconds'],'variants':len(record['variants'])}),flush=True)
  assert all(torch.equal(v,original[k]) for k,v in model.named_parameters()),'Checkpoint model changed'
 d.write(OUT/f'evaluation_worker_{rank}_status.json',{'completed':True,'jobs':len(jobs),'checkpoint_unchanged':sha256_file(d.CKPT)==p['checkpoint_sha256']})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibrate','worker']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);a=p.parse_args();calibrate() if a.mode=='calibrate' else worker(a.rank,a.workers,a.limit)
