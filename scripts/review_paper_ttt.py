"""Deterministic RGB/GT/input sheets; approval requires actual image inspection."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
import torch,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,gate,write
from paper_unavailable import unavailable
from motionttt.contracts import RecoveryTargets
from motionttt.runtime import sha256_file
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask

def digest(row):return hashlib.sha256(row['job']['id'].encode()).hexdigest()

def export(pilot=False):
 gate();rows=json.loads((OUT/'episode_index.json').read_text());assert rows
 if pilot:selected=rows
 else:
  status=json.loads((OUT/'preparation_status.json').read_text());assert status['completed']==status['requested']
  coverage={}
  for r in rows:
   key=(r['job']['row']['source_rendering_batch'],r['job']['split'],r['job']['part'])
   coverage.setdefault(key,[]).append(r)
  chosen={min(v,key=digest)['job']['id']:min(v,key=digest) for v in coverage.values()}
  # Every development condition is inspected; training coverage is deterministic
  # per retained rendering batch, split and limb, independent of model quality.
  chosen.update({r['job']['id']:r for r in rows if r['job']['split']!='train'})
  selected=sorted(chosen.values(),key=digest)
 labels=json.loads((OUT/'offline_labels.json').read_text());dest=OUT/('pilot_visual_audit' if pilot else 'visual_audit');dest.mkdir(exist_ok=True);sheets=[];cards=[]
 for n,r in enumerate(selected):
  obs=load_observation_bundle(r['job']['row']['observations']);label=labels[r['job']['row']['candidate_id']];lab=load_motion_labels(label['labels'],obs.frame_ids)
  if unavailable(r):
   meta={'deployment':r['deployment'],'support':[],'selection':{'selected_part_id':'NA'}};targets=RecoveryTargets.from_observations(obs)
   D=load_mask(r['deployment_mask_path']) if r['deployment_mask_path'] else np.zeros((len(obs.frame_ids),int(obs.image_size[0,1]),int(obs.image_size[0,0])),bool)
  else:
   ep,meta=load_episode_bank(r['bank']);targets=ep.targets;D=load_mask(Path(r['bank']).parent/'deployment.npz')
  uv,_,legal=project_world(lab.mesh_world,targets);di=meta['deployment'];first,stop=(di['first_frame'],di['stop_frame']) if di else (0,len(obs.frame_ids));times=[('D start',first,D),('D mid',(first+stop-1)//2,D),('D end',stop-1,D)]
  for i,s in enumerate(meta['support']):
   interval=s['interval'];S=load_mask(s['mask_path']);times.append((f'S{i} {s["duration"]:.2f}s',(interval['first_frame']+interval['stop_frame']-1)//2,D|S))
  panels=[]
  for title,t,mask in times:
   image=cv2.cvtColor(cv2.imread(obs.rgb_paths[t]),cv2.COLOR_BGR2RGB);h,w=image.shape[:2];variants=[image.copy(),image.copy(),image.copy()];variants[2][mask[t]]=0
   for i,q in enumerate(uv[t].numpy()):
    if bool(legal[t,i]&lab.label_valid[t,i]) and 0<=q[0]<w and 0<=q[1]<h:cv2.circle(variants[1],tuple(q.astype(int)),2,(30,220,35),-1)
   cells=[]
   for name,im in zip(['RGB','GT audit','physical input'],variants):
    cell=np.full((208,210,3),245,np.uint8);factor=min(202/w,171/h);small=cv2.resize(im,(max(1,round(w*factor)),max(1,round(h*factor))));yy=32+(172-small.shape[0])//2;xx=(210-small.shape[1])//2;cell[yy:yy+small.shape[0],xx:xx+small.shape[1]]=small;cv2.putText(cell,f'{title} f{t}',(4,12),cv2.FONT_HERSHEY_SIMPLEX,.32,(20,20,20),1);cv2.putText(cell,name,(4,26),cv2.FONT_HERSHEY_SIMPLEX,.34,(20,20,20),1);cells.append(cell)
   panels.append(np.concatenate(cells,1))
  while len(panels)<5:panels.append(np.full_like(panels[0],240))
  card=np.concatenate(panels,0);header=np.full((40,card.shape[1],3),250,np.uint8);cv2.putText(header,f'{n+1} {r["job"]["split"]} {r["job"]["part"]} support part{meta["selection"]["selected_part_id"]}',(4,15),cv2.FONT_HERSHEY_SIMPLEX,.38,(15,15,15),1);cv2.putText(header,r['job']['id'][-82:],(4,31),cv2.FONT_HERSHEY_SIMPLEX,.28,(15,15,15),1);cards.append((np.concatenate([header,card],0),r['job']['id']))
  if len(cards)==4 or n==len(selected)-1:
   while len(cards)<4:cards.append((np.full_like(cards[0][0],250),None))
   page=np.concatenate([np.concatenate([cards[0][0],cards[1][0]],1),np.concatenate([cards[2][0],cards[3][0]],1)],0);path=dest/f'coverage_{len(sheets)+1:03d}.jpg';cv2.imwrite(str(path),cv2.cvtColor(page,cv2.COLOR_RGB2BGR));sheets.append({'path':str(path),'sha256':sha256_file(path),'condition_ids':[i for _,i in cards if i]});cards=[]
 write(dest/'export.json',{'approved':False,'actual_image_inspection':False,'plan_sha256':sha256_file(OUT/'preparation_plan.json'),'index_sha256':sha256_file(OUT/'episode_index.json'),'sheets':sheets,'selected_conditions':[r['job']['id'] for r in selected],'unavailable_conditions':[{"id":r['job']['id'],"reason":r['reason']} for r in selected if unavailable(r)],'scope':'all development conditions plus SHA representatives for every training batch/split/limb; GT only in offline visual audit'});print('exported',len(selected),'conditions in',len(sheets),'sheets',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');x=p.parse_args();export(x.pilot)
