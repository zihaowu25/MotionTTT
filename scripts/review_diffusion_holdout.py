"""Deterministic RGB/GT projection sheets; release requires explicit actual review."""
from pathlib import Path
import sys,json,cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.data.episode_bank import load_episode_bank
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask
OUT=ROOT/'assets/diagnostics/diffusion_holdout_v1'
rows=json.loads((OUT/'episode_index.json').read_text());dest=OUT/'visual_audit';dest.mkdir(parents=True,exist_ok=True);sheets=[]
for no,r in enumerate(rows):
 job=r['job'];ep,_=load_episode_bank(r['path'],'cpu',r['metadata']);obs=load_observation_bundle(job['row']['observations']);lab=load_motion_labels(job['row']['labels'],obs.frame_ids);uv,_,legal=project_world(lab.mesh_world,ep.targets);duv,_,dlegal=project_world(ep.final_task.proposal.mesh_world(),ep.targets);mask=load_mask(r['metadata']['deployment_mask_path']);interval=r['metadata']['deployment_interval'];first,stop=interval['first_frame'],interval['stop_frame'];times=sorted({0,max(0,first-1),first,(first+stop-1)//2,stop-1,min(len(obs.frame_ids)-1,stop),int(obs.frame_valid.sum())-1});panels=[]
 for t in times:
  image=cv2.cvtColor(cv2.imread(obs.rgb_paths[t]),cv2.COLOR_BGR2RGB);h,w=image.shape[:2];variants=[image.copy(),image.copy(),image.copy()];variants[2][mask[t]]=0
  for vertex,point in enumerate(uv[t].numpy()):
   if bool(legal[t,vertex]&lab.label_valid[t,vertex]) and 0<=point[0]<w and 0<=point[1]<h:cv2.circle(variants[1],tuple(point.astype(int)),1,(30,240,30),-1)
  for vertex,point in enumerate(duv[t].numpy()):
   if bool(dlegal[t,vertex]) and 0<=point[0]<w and 0<=point[1]<h:cv2.circle(variants[2],tuple(point.astype(int)),1,(240,60,40),-1)
  cards=[]
  for name,img in zip(['RGB target','GT body projection','Masked RGB + frozen'],variants):
   canvas=np.full((280,320,3),248,np.uint8);scale=min(310/w,240/h);small=cv2.resize(img,(round(w*scale),round(h*scale)));y=35+(240-small.shape[0])//2;x=(320-small.shape[1])//2;canvas[y:y+small.shape[0],x:x+small.shape[1]]=small;cv2.putText(canvas,f'{name} / f{t}',(6,20),cv2.FONT_HERSHEY_SIMPLEX,.43,(15,15,15),1);cards.append(canvas)
  panels.append(np.concatenate(cards,axis=1))
 path=dest/f'condition_{no+1:02d}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.concatenate(panels,axis=0),cv2.COLOR_RGB2BGR));sheets.append({'condition_id':job['id'],'source_group':job['source_group'],'path':str(path),'sha256':d.sha256_file(path),'frames':times})
d.write(dest/'export.json',{'approved':False,'plan_sha256':d.sha256_file(OUT/'preparation_plan.json'),'index_sha256':d.sha256_file(OUT/'episode_index.json'),'sheets':sheets,'contains_labels_only_for_offline_visual_audit':True,'renderer_sha256':d.sha256_file(Path(__file__))});print({'sheets':len(sheets)})
