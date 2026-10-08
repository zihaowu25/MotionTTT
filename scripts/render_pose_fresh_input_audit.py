"""Offline input audit showing the actual freshly extracted support coordinates."""
import argparse,json,os,re,sys
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--index',type=Path);p.add_argument('--selection-export',type=Path);p.add_argument('--output-name',required=True);p.add_argument('--provisional',action='store_true');x=p.parse_args()
 if not re.fullmatch('[A-Za-z0-9_-]+',x.output_name):raise ValueError('Safe output name required')
 os.environ['MOTIONTTT_POSE_RUN']=x.run_id;torch.set_num_threads(2);cv2.setNumThreads(2)
 from motionttt.pose_recovery.runtime import OUT,gate,write,digest
 from motionttt.ttt.inputs import load_inputs
 from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
 from motionttt.losses.observation_recovery import project_world
 from motionttt.observations.raster_occlusion import load_mask
 plan=gate();index=x.index or OUT/'episode_index.json';all_rows=json.loads(index.read_text());known={j['id'] for j in plan['jobs']}
 ids={r['job']['id'] for r in all_rows}
 if len(ids)!=len(all_rows) or not ids.issubset(known):raise ValueError('Unknown/duplicate input conditions')
 if not x.provisional and ids!=known:raise ValueError('Formal audit requires every planned condition')
 if x.selection_export:
  original=json.loads(x.selection_export.read_text());selected=set(original['selected_conditions'])
  if not selected.issubset(ids):raise ValueError('Audit selection unavailable')
  binding={'original_export_sha256':sha256_file(x.selection_export)}
 else:
  if not x.provisional:raise ValueError('Formal supplement must use original sealed visual selection')
  selected=ids;binding={}
 out=OUT/('previews' if x.provisional else 'audits')/x.output_name
 out.mkdir(parents=True,exist_ok=False);labels=json.loads((OUT/'offline_labels.json').read_text());sheets=[];cards=[];receipts={}
 for row in sorted([r for r in all_rows if r['job']['id'] in selected and r['status']!='input_failure'],key=lambda r:digest(r['job']['id'])):
  ident=row['job']['id'];receipt=OUT/'inputs'/ident/'receipt.json'
  if json.loads(receipt.read_text())!=row:raise ValueError('Input receipt changed')
  receipts[ident]=sha256_file(receipt);ep,_=load_inputs(row,'cpu');obs=load_observation_bundle(row['job']['row']['observations']);labmeta=labels[row['job']['row']['candidate_id']]
  if sha256_file(labmeta['labels'])!=labmeta['labels_sha256']:raise ValueError('Audit label checksum mismatch')
  lab=load_motion_labels(labmeta['labels'],ep.targets.frame_ids);gt_uv,_,legal=project_world(lab.mesh_world,ep.targets)
  folder=Path(row['bank']).parent;D=load_mask(folder/'deployment.npz');roles=[('D',D,ep.targets.uv,ep.O)]
  roles += [(f'D+S{i}',D|load_mask(folder/f'support_{i}.npz'),support.task.context.uv,support.task.context.allowed) for i,support in enumerate(ep.support)]
  panels=[]
  for role,mask,uv,allowed in roles:
   active=np.flatnonzero(mask.any((1,2)))
   for frame in (active[0],active[len(active)//2],active[-1]):
    image=cv2.imread(str(obs.rgb_paths[frame]));image[mask[frame]]=0
    for a,b in gt_uv[frame][legal[frame]&lab.label_valid[frame]].numpy():
     if 0<=a<image.shape[1] and 0<=b<image.shape[0]:cv2.circle(image,(round(float(a)),round(float(b))),1,(255,0,255),-1)
    for a,b in uv[frame][allowed[frame]].numpy():
     if np.isfinite([a,b]).all() and 0<=a<image.shape[1] and 0<=b<image.shape[0]:cv2.circle(image,(round(float(a)),round(float(b))),1,(0,220,0),-1)
    tile=np.full((224,288,3),245,np.uint8);tile[32:]=cv2.resize(image,(288,192));cv2.putText(tile,f'{role} fresh UV f{frame}',(4,20),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,0,0),1);panels.append(tile)
  sheet=np.concatenate([np.concatenate(panels[k:k+3],1) for k in range(0,len(panels),3)],0);header=np.full((48,sheet.shape[1],3),245,np.uint8)
  cv2.putText(header,ident[-110:],(4,15),cv2.FONT_HERSHEY_SIMPLEX,.28,(0,0,0),1);cv2.putText(header,'Magenta: offline GT | Green: actual context UV',(4,35),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1);sheet=np.concatenate([header,sheet],0)
  dest=out/'cards'/f'{ident}.jpg';dest.parent.mkdir(exist_ok=True);assert cv2.imwrite(str(dest),sheet);cards.append((sheet,ident))
  if len(cards)==4:
   height=max(v.shape[0] for v,_ in cards);tiles=[]
   for image,_ in cards:
    tile=np.full((height,864,3),245,np.uint8);tile[:len(image)]=image;tiles.append(tile)
   page=np.concatenate([np.concatenate(tiles[:2],1),np.concatenate(tiles[2:],1)],0);dest=out/f'coverage_{len(sheets)+1:03d}.jpg';assert cv2.imwrite(str(dest),page);sheets.append({'path':str(dest),'sha256':sha256_file(dest),'condition_ids':[i for _,i in cards]});cards=[]
 if cards:
  height=max(v.shape[0] for v,_ in cards);tiles=[]
  for image,_ in cards:
   tile=np.full((height,864,3),245,np.uint8);tile[:len(image)]=image;tiles.append(tile)
  tiles += [np.full_like(tiles[0],245)]*(4-len(tiles));dest=out/f'coverage_{len(sheets)+1:03d}.jpg';assert cv2.imwrite(str(dest),np.concatenate([np.concatenate(tiles[:2],1),np.concatenate(tiles[2:],1)],0));sheets.append({'path':str(dest),'sha256':sha256_file(dest),'condition_ids':[i for _,i in cards]})
 write(out/'export.json',dict(**binding,plan_sha256=sha256_file(OUT/'plan.json'),index_sha256=sha256_file(index),renderer_sha256=sha256_file(Path(__file__)),input_receipt_sha256=receipts,sheets=sheets,selected_conditions=sorted(selected),provisional=x.provisional,GT_for_offline_audit_only=True,actual_image_inspection=False,approved=False,scope='actual fresh context UV per deployment/support role; supplements target-evidence contact sheets'))
 print('fresh-context audit',len(receipts),'conditions',len(sheets),'sheets',out,flush=True)
if __name__=='__main__':main()
