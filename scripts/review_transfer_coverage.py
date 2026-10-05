"""Offline RGB/GT/support audit export; no automatic visual approval."""
from pathlib import Path
import sys,json,cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import validate_diffusion_adaptation as d
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.data.episode_bank import load_episode_bank
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask
OUT=ROOT/'assets/diagnostics/diffusion_transfer_v2'
p=json.loads((OUT/'preparation_plan.json').read_text());rows=json.loads((OUT/'episode_index.json').read_text());newids={j['id'] for j in p['jobs']};new=[r for r in rows if r['job']['id'] in newids];dest=OUT/'visual_audit';dest.mkdir(parents=True,exist_ok=True);cards=[];sheets=[]
def interval_mid(x):return (x['first_frame']+x['stop_frame']-1)//2
for no,r in enumerate(new):
 job=r['job'];ep,_=load_episode_bank(r['path'],'cpu',r['metadata']);obs=load_observation_bundle(job['row']['observations']);lab=load_motion_labels(job['row']['labels'],obs.frame_ids);uv,_,legal=project_world(lab.mesh_world,ep.targets);fuv,_,flegal=project_world(ep.final_task.proposal.mesh_world(),ep.targets);D=load_mask(r['metadata']['deployment_mask_path']);C=load_mask(r['metadata']['check_mask_path']);support_masks=[load_mask(s['mask_path']) for s in r['metadata']['support']];di=r['metadata']['deployment_interval'];times=[('D start',di['first_frame'],D),('D mid',interval_mid(di),D),('D end',di['stop_frame']-1,D),('S0 mid',interval_mid(r['metadata']['support'][0]['interval']),D|C|support_masks[0]),('S1 mid',interval_mid(r['metadata']['support'][1]['interval']),D|C|support_masks[1])];panels=[]
 for title,t,mask in times:
  image=cv2.cvtColor(cv2.imread(obs.rgb_paths[t]),cv2.COLOR_BGR2RGB);height,width=image.shape[:2];variants=[image.copy(),image.copy(),image.copy()];variants[2][mask[t]]=0
  for v,point in enumerate(uv[t].numpy()):
   if bool(legal[t,v]&lab.label_valid[t,v]) and 0<=point[0]<width and 0<=point[1]<height:cv2.circle(variants[1],tuple(point.astype(int)),2,(20,230,30),-1)
  if title.startswith('D'):
   for v,point in enumerate(fuv[t].numpy()):
    if bool(flegal[t,v]) and 0<=point[0]<width and 0<=point[1]<height:cv2.circle(variants[2],tuple(point.astype(int)),2,(240,55,35),-1)
  x0,y0,x1,y1=0,0,width,height
  row=[]
  for name,img in zip(['RGB','GT projection','D frozen / DS input'],variants):
   img=img[y0:y1,x0:x1];h,w=img.shape[:2];canvas=np.full((238,288,3),245,np.uint8);scale=min(280/w,195/h);small=cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))));yy=35+(195-small.shape[0])//2;xx=(288-small.shape[1])//2;canvas[yy:yy+small.shape[0],xx:xx+small.shape[1]]=small;cv2.putText(canvas,f'{title} f{t} {name}',(4,19),cv2.FONT_HERSHEY_SIMPLEX,.38,(15,15,15),1);row.append(canvas)
  panels.append(np.concatenate(row,axis=1))
 card=np.concatenate(panels,axis=0);header=np.full((40,card.shape[1],3),250,np.uint8);cv2.putText(header,f'{no+1:02d} {job["split"]} {job["source_group"]} {job["part"]}{job["part_id"]}',(5,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(5,5,5),1);cv2.putText(header,job['id'][-95:],(5,33),cv2.FONT_HERSHEY_SIMPLEX,.3,(5,5,5),1);cards.append((np.concatenate([header,card]),job['id']))
 if len(cards)==4 or no==len(new)-1:
  while len(cards)<4:cards.append((np.full_like(cards[0][0],250),None))
  sheet=np.concatenate([np.concatenate([cards[0][0],cards[1][0]],axis=1),np.concatenate([cards[2][0],cards[3][0]],axis=1)],axis=0);file=dest/f'coverage_{len(sheets)+1:02d}.jpg';cv2.imwrite(str(file),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR));sheets.append({'path':str(file),'sha256':d.sha256_file(file),'condition_ids':[id for _,id in cards if id]});cards=[]
 d.write(dest/'export_progress.json',{'exported_conditions':no+1,'requested_conditions':len(new)})
d.write(dest/'export.json',{'approved':False,'actual_image_inspection':False,'plan_sha256':d.sha256_file(OUT/'preparation_plan.json'),'index_sha256':d.sha256_file(OUT/'episode_index.json'),'sheets':sheets,'new_condition_ids':[r['job']['id'] for r in new],'reused_condition_ids':[r['job']['id'] for r in p['reused']],'renderer_sha256':d.sha256_file(__file__),'scope':'all new deployment boundaries and both support midpoints; prepared full-frame coordinates; source-video ROI not reapplied; GT only in offline audit'});print({'new_conditions':len(new),'sheets':len(sheets)},flush=True)
