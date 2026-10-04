"""Offline GT audit of every E0 raster, kept separate from label-free preparation."""
from pathlib import Path
import argparse,json,sys
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from prepare_observation_adaptation import OUT
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.losses.observation_recovery import project_world
from motionttt.runtime import sha256_file

def panel(image,title,uv=None,select=None,parts=None,target=None):
 image=image.copy()
 if uv is not None:
  for j,p in enumerate(uv):
   if select is not None and not select[j]:continue
   if np.isfinite(p).all() and 0<=p[0]<image.shape[1] and 0<=p[1]<image.shape[0]:
    color=(0,220,0) if parts is not None and parts[j]==target else (220,80,220)
    cv2.circle(image,tuple(np.rint(p).astype(int)),3,color,-1)
 H,W=image.shape[:2];res=cv2.resize(image,(300,320));cv2.rectangle(res,(0,0),(300,22),(20,20,20),-1);cv2.putText(res,title,(4,15),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1);return res

def export(limit=None):
 torch.set_num_threads(2);p=json.loads((OUT/'preparation_plan.json').read_text());parts=np.asarray(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part']);records=[]
 for job in p['jobs']:
  receipt=OUT/'receipts'/(job['id']+'.json')
  if not receipt.exists():continue
  r=json.loads(receipt.read_text())
  if r['status']!='complete':continue
  if limit is not None and len(records)>=limit:break
  ep,meta=load_episode_bank(r['path'],expected_metadata=r['metadata']);obs=load_observation_bundle(job['row']['observations']);lab=load_motion_labels(job['row']['labels'],obs.frame_ids);uv,_,legal=project_world(lab.mesh_world,ep.targets);D=load_mask(meta['deployment_mask_path']);hit=points_in_raster(uv,D)&legal&lab.label_valid;part=torch.tensor(parts==job['part_id']);first=meta['deployment_interval']['first_frame'];stop=meta['deployment_interval']['stop_frame'];during=torch.zeros(len(uv),dtype=torch.bool);during[first:stop]=True;inview=(uv[...,0]>=0)&(uv[...,0]<ep.targets.image_size[:,None,0])&(uv[...,1]>=0)&(uv[...,1]<ep.targets.image_size[:,None,1]);den=legal&inview&lab.label_valid&part[None]&during[:,None]
  stat={'condition_id':job['id'],'split':job['split'],'source_group':job['source_group'],'part':job['part'],'duration':job['duration'],'erased_vertices':int(hit.sum()),'target_purity':float((hit&part[None]).sum()/hit.sum().clamp_min(1)),'target_coverage':float((hit&part[None]).sum()/den.sum().clamp_min(1)),'purity_ge_80pct':bool(float((hit&part[None]).sum()/hit.sum().clamp_min(1))>=.8),'reliable_observed_points':int(ep.O.sum()),'reliable_support_points':[int(s.target_mask.sum()) for s in ep.support],'input_sha256':r['sha256'],'teacher_sha256':r['teacher_sha256']};tiles=[]
  for t in [first,min(stop-1,(first+stop)//2),stop-1]:
   image=cv2.imread(obs.rgb_paths[t]);masked=image.copy();masked[D[t]]=0
   tiles.append(np.concatenate([panel(image,f'D original frame {t}'),panel(masked,'physical erasure'),panel(masked,'GT projection green=target',uv[t].numpy(),legal[t].numpy(),parts,job['part_id']),panel(masked,'fresh permitted observations',ep.final_task.context.uv[t].numpy(),(ep.O[t]&(ep.final_task.context.confidence[t]>0)).numpy(),parts,job['part_id'])],axis=1))
  C=load_mask(meta['check_mask_path'])
  for i,s in enumerate(ep.support):
   S=load_mask(meta['support'][i]['mask_path']);interval=meta['support'][i]['interval'];t=(interval['first_frame']+interval['stop_frame']-1)//2;image=cv2.imread(obs.rgb_paths[t]);masked=image.copy();masked[D[t]|C[t]|S[t]]=0
   tiles.append(np.concatenate([panel(image,f'S{i} original frame {t}'),panel(masked,'D + V + S'),panel(masked,'GT audit only',uv[t].numpy(),legal[t].numpy(),parts,job['part_id']),panel(masked,'fresh student observations',s.task.context.uv[t].numpy(),(s.task.context.allowed[t]&(s.task.context.confidence[t]>0)).numpy(),parts,job['part_id'])],axis=1))
  vp=meta['check_interval'];t=(vp['first_frame']+vp['stop_frame']-1)//2;image=cv2.imread(obs.rgb_paths[t]);masked=image.copy();masked[D[t]|C[t]]=0
  tiles.append(np.concatenate([panel(image,f'V check original frame {t}'),panel(masked,'D + V independent check'),panel(masked,'GT audit only',uv[t].numpy(),legal[t].numpy(),parts,job['part_id']),panel(masked,'fresh query observations',ep.query_task.context.uv[t].numpy(),(ep.A[t]&(ep.query_task.context.confidence[t]>0)).numpy(),parts,job['part_id'])],axis=1))
  sheet=OUT/'visual_audit'/'sheets'/(job['id']+'.jpg');sheet.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(sheet),np.concatenate(tiles,axis=0),[cv2.IMWRITE_JPEG_QUALITY,88]);stat['sheet_path']=str(sheet);stat['sheet_sha256']=sha256_file(sheet);records.append(stat)
 d.write(OUT/'visual_audit'/'coverage.json',records);d.write(OUT/'visual_audit'/'pending_review.json',{'approved':False,'requires_actual_image_inspection':True,'plan_sha256':sha256_file(OUT/'preparation_plan.json'),'sheets':records});print({'sheets':len(records),'purity_median':float(np.median([x['target_purity'] for x in records])) if records else None})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int);a=p.parse_args();export(a.limit)
