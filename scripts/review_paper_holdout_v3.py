"""All new held-out RGB-to-body correspondence sheets, never auto approved."""
from pathlib import Path
import sys,json,cv2
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_holdout_v3 import OUT,ASSET,gate
from prepare_paper_ttt import write
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.contracts import RecoveryTargets
from motionttt.losses.observation_recovery import project_world
from motionttt.runtime import sha256_file

gate();manifest=OUT/'manifests/clips.jsonl';rows=[json.loads(x) for x in manifest.read_text().splitlines()];dest=ASSET/'visual_audit';dest.mkdir(exist_ok=True);cards=[];sheets=[]
for n,r in enumerate(rows):
 obs=load_observation_bundle(r['observations']);lab=load_motion_labels(r['labels'],obs.frame_ids);uv,_,legal=project_world(lab.mesh_world,RecoveryTargets.from_observations(obs));panels=[]
 for t in [0,len(obs.frame_ids)//2,len(obs.frame_ids)-1]:
  image=cv2.cvtColor(cv2.imread(obs.rgb_paths[t]),cv2.COLOR_BGR2RGB);h,w=image.shape[:2];overlay=image.copy()
  for i,q in enumerate(uv[t].numpy()):
   if bool(legal[t,i]&lab.label_valid[t,i]) and 0<=q[0]<w and 0<=q[1]<h:cv2.circle(overlay,tuple(q.astype(int)),2,(20,230,35),-1)
  cells=[]
  for title,im in [('RGB',image),('GT correspondence',overlay)]:
   cell=np.full((260,240,3),245,np.uint8);factor=min(230/w,230/h);small=cv2.resize(im,(max(1,round(w*factor)),max(1,round(h*factor))));yy=25+(230-small.shape[0])//2;xx=(240-small.shape[1])//2;cell[yy:yy+small.shape[0],xx:xx+small.shape[1]]=small;cv2.putText(cell,f'{title} f{t}',(4,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(10,10,10),1);cells.append(cell)
  panels.append(np.concatenate(cells,1))
 card=np.concatenate(panels,0);header=np.full((40,480,3),250,np.uint8);cv2.putText(header,f'{n+1} {r["person_group_id"]}',(4,15),cv2.FONT_HERSHEY_SIMPLEX,.42,(5,5,5),1);cv2.putText(header,r['candidate_id'][-72:],(4,32),cv2.FONT_HERSHEY_SIMPLEX,.28,(5,5,5),1);cards.append((np.concatenate([header,card]),r['candidate_id']))
 if len(cards)==4 or n==len(rows)-1:
  while len(cards)<4:cards.append((np.full_like(cards[0][0],250),None))
  page=np.concatenate([np.concatenate([cards[0][0],cards[1][0]],1),np.concatenate([cards[2][0],cards[3][0]],1)],0);p=dest/f'coverage_{len(sheets)+1:03d}.jpg';cv2.imwrite(str(p),cv2.cvtColor(page,cv2.COLOR_RGB2BGR));sheets.append({'path':str(p),'sha256':sha256_file(p),'candidate_ids':[i for _,i in cards if i]});cards=[]
write(dest/'export.json',{'approved':False,'actual_image_inspection':False,'plan_sha256':sha256_file(ASSET/'plan.json'),'manifest_sha256':sha256_file(manifest),'sheets':sheets,'sources':len(rows),'scope':'all new source clips, 0/mid/end body-camera-frame correspondence'});print('exported new source sheets',len(sheets),flush=True)
