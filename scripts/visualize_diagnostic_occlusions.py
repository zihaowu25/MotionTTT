"""Offline verification of dynamic RGB masks against independent body projections."""
from pathlib import Path
import json,sys
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.data.episode_bank import load_episode_bank
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.pixel_occlusion import points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
OUT=d.OUT/'controlled'
def tile(obs,uv,parts,rects,t,title):
 image=cv2.cvtColor(cv2.imread(obs.rgb_paths[t]),cv2.COLOR_BGR2RGB);h,w=image.shape[:2]
 for rr in rects:
  if rr['first_frame']<=t<rr['stop_frame']:
   x0,y0,x1,y1=rr['xyxy'];image[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]=0
 for i,p in enumerate(uv[t].numpy()):
  if np.isfinite(p).all() and 0<=p[0]<w and 0<=p[1]<h:
   color=(50,200,70) if parts[i] in (4,5) else (50,110,230) if parts[i] in (2,3) else (220,150,50);cv2.circle(image,tuple(np.rint(p).astype(int)),2,color,-1)
 canvas=np.full((350,400,3),245,np.uint8);scale=min(400/w,290/h);im=cv2.resize(image,(round(w*scale),round(h*scale)));x=(400-im.shape[1])//2;y=50+(290-im.shape[0])//2;canvas[y:y+im.shape[0],x:x+im.shape[1]]=im;cv2.putText(canvas,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(20,20,20),1,cv2.LINE_AA);cv2.putText(canvas,f'frame {t}; GT overlay (offline audit)',(8,38),cv2.FONT_HERSHEY_SIMPLEX,.4,(20,20,20),1,cv2.LINE_AA);return canvas

def main():
 torch.set_num_threads(2);dest=OUT/'mask_review';dest.mkdir(parents=True,exist_ok=True);parts=json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'];cases=[]
 for rpath in sorted((OUT/'receipts').glob('*.json')):
  receipt=json.loads(rpath.read_text());job=receipt['job'];file=dest/(job['id']+'.jpg')
  if receipt['status']!='complete' or not receipt['variants']:continue
  if file.exists():continue
  row=job['row'];obs=load_observation_bundle(row['observations']);labels=load_motion_labels(row['labels'],obs.frame_ids);ep,meta=load_episode_bank(receipt['variants'][0]['path']);uv,_,legal=project_world(labels.mesh_world,ep.targets);pp=meta['pixel_plan'];dep=pp['deployment_rectangles'];interval=pp['deployment_interval'];mid=(interval['first_frame']+interval['stop_frame'])//2;images=[tile(obs,uv,parts,dep,mid,f'Deployment: {job["part"]} {job["duration"]:g}s')];metrics=[];region=points_in_rectangles(uv,obs.image_size,[FixedImageRectangle(**x) for x in dep])&legal;hist=d.parts_hist(region,torch.tensor(parts));desired=(4,5) if job['part']=='legs' else (2,3)
  for variant in receipt['variants']:
   if variant['status']!='complete':continue
   pp=variant['metadata']['pixel_plan'];episode,_=load_episode_bank(variant['path'])
   for i in range(2):
    plan=pp['tasks'][i];iv=pp['support_intervals'][i];t=(iv['first_frame']+iv['stop_frame'])//2;name=variant['support_mode'].replace('part_duration_matched','Part+time matched').replace('part_matched_duration_mismatch','Part match, time mismatch').replace('part_mismatch_duration_matched','Part mismatch, time match').replace('both_mismatched','Both mismatched');images.append(tile(obs,uv,parts,plan['pixel_rectangles'],t,f'{name} / S{i+1} {iv["requested_seconds"]:g}s'));mask=episode.support[i].target_mask;hist_s=d.parts_hist(mask,torch.tensor(parts));metrics.append({'mode':variant['support_mode'],'support':i,'interval':iv,'part_histogram':hist_s,'desired_part_fraction':sum(hist_s['fraction'][k] for k in desired)})
  while len(images)<9:images.append(np.full((350,400,3),245,np.uint8))
  sheet=np.concatenate([np.concatenate(images[i:i+3],1) for i in range(0,9,3)],0);cv2.imwrite(str(file),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR));record={'condition_id':job['id'],'sheet':str(file),'sheet_sha256':d.sha256_file(file),'deployment_part_histogram':hist,'deployment_desired_part_fraction':sum(hist['fraction'][k] for k in desired),'support':metrics,'scope':'GT project overlay and estimated 2D support masks; no claim of natural visibility'};d.write(dest/(job['id']+'.json'),record);cases.append(record)
 d.write(dest/'export.json',{'exported_cases_total':len(list(dest.glob('*.jpg'))),'new_cases':len(cases),'status':'exported_requires_visual_review'});print({'new_cases':len(cases),'total':len(list(dest.glob('*.jpg')))})
if __name__=='__main__':main()
