"""RGB-selected, source-disjoint small BEDLAM training pilot.

Screening sees pixels only. Body parameters enter only after fixed crop selection.
"""
from pathlib import Path
import sys,argparse,json,hashlib,copy,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,cv2,av
from motionttt.paths import ProjectPaths
from motionttt.data.preparation import bedlam_source_records,load_topology,_sparse_surface
from motionttt.data.body_projection import find_gendered_models,inspect_model,load_animation_frames,build_model,generate_animation_geometry
from motionttt.data.scene_geometry import camera_from_scene_world,body_motion_reference,body_motion_to_scene_world
from motionttt.data.manifests import split_source_groups,write_jsonl,sha256_file
from motionttt.data.clip_dataset import save_motion_labels
from motionttt.contracts import MotionLabels
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_training_pilot_v1')
ASSET=ROOT/'assets/preparation/training_pilot_v1'
def js(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
SOURCE_CONFIG=ROOT/'configs/data/bedlam_pilot.json'
_SOURCE_RECORDS=None
ALLOW_RESUME=False
def sources():
 global _SOURCE_RECORDS
 if _SOURCE_RECORDS is None:_SOURCE_RECORDS=bedlam_source_records(json.loads(SOURCE_CONFIG.read_text()),ProjectPaths.load())
 return _SOURCE_RECORDS
def screen(args):
 from ultralytics import YOLO
 torch.set_num_threads(2);model=YOLO(str(ROOT.parent/'open-source/DuoMo/data/third_party/yolo/yolov8x.pt'))
 records=sources();sequences=sorted({r['scene_record']['sequence'] for r in records});receipt=ASSET/'screen'/f'worker_{args.rank}.json';out=json.loads(receipt.read_text()) if ALLOW_RESUME and receipt.exists() else [];done={r['sequence'] for r in out}
 for seq in sequences[args.rank::args.workers]:
  if seq in done:continue
  record=next(r['scene_record'] for r in records if r['scene_record']['sequence']==seq)
  cap=cv2.VideoCapture(record['video']);frames=[]
  for i in range(min(120,int(record['frames']))):
   ok,im=cap.read();assert ok;frames.append(im)
  cap.release();t=len(frames);h,w=frames[0].shape[:2];tracks={};model.predictor=None
  for i,im in enumerate(frames):
   r=model.track(im,persist=True,tracker='bytetrack.yaml',classes=[0],conf=.5,device=torch.device('cuda:0'),imgsz=640,verbose=False)[0]
   if r.boxes.id is not None:
    for identity,box in zip(r.boxes.id.cpu().tolist(),r.boxes.xyxy.cpu().numpy()):tracks.setdefault(int(identity),[]).append((i,box))
  ranked=sorted(tracks.items(),key=lambda kv:len(kv[1])*np.mean([(b[2]-b[0])*(b[3]-b[1]) for _,b in kv[1]]),reverse=True)
  accepted=0
  for identity,track in ranked[:6]:
   if len(track)<.97*t:continue
   boxes=np.stack([b for _,b in track]);lo=boxes[:,:2].min(0);hi=boxes[:,2:].max(0);padding=np.maximum((hi-lo)*.06,12)
   x0,y0=np.maximum(np.floor(lo-padding).astype(int),0);x1,y1=np.minimum(np.ceil(hi+padding).astype(int),[w,h]);x1-=int((x1-x0)%2);y1-=int((y1-y0)%2)
   if x1-x0<60 or y1-y0<100:continue
   cropped=[im[y0:y1,x0:x1] for im in frames];counts=[]
   for start in range(0,t,16):
    predictions=model.predict(cropped[start:start+16],classes=[0],conf=.5,iou=.5,device=torch.device('cuda:0'),imgsz=640,verbose=False)
    counts.extend(len(r.boxes) for r in predictions)
   entry={'sequence':seq,'track_id':identity,'roi_xyxy':[int(x0),int(y0),int(x1),int(y1)],'frames':t,'source_video':record['video'],'source_video_sha256':record['video_sha256'],'counts':counts,'selection_uses':'RGB tracking and person detection only; no body labels or reconstruction errors','eligible':max(counts)<=1 and sum(c==1 for c in counts)>=.9*t}
   out.append(entry)
   if entry['eligible']:
    accepted+=1
    sample=np.concatenate([cv2.resize(cropped[k],(240,400)) for k in [0,t//2,t-1]],1);dest=ASSET/'previews'/f'{seq}_track{identity}_RGB.jpg';dest.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(dest),sample)
   if accepted>=2:break
  js(ASSET/'screen'/f'worker_{args.rank}.json',out)
  print(json.dumps({'sequence':seq,'eligible':accepted,'screened_total':len(out)}),flush=True)
 js(ASSET/'screen'/f'worker_{args.rank}.json',out)
def associate(args):
 paths=ProjectPaths.load();cfg=json.loads((SOURCE_CONFIG).read_text());mapping,joints,weights,parts,topology=load_topology(cfg,paths,DATA)
 records=sources();models={g:inspect_model(g,p) for g,p in find_gendered_models(paths.assets_root/'body_models/smplx_v1_1').items()};items=[]
 for f in sorted((ASSET/'screen').glob('worker_*.json')):items.extend(x for x in json.loads(f.read_text()) if x['eligible'])
 items=items[args.rank::args.workers]
 matched=[];rejected=[];seen=set();model_cache={}
 for item in items:
  scene=[r for r in records if r['scene_record']['sequence']==item['sequence']];record=scene[0]['scene_record'];t=item['frames'];ids=np.array([0,t//2,t-1]);x0,y0,x1,y1=item['roi_xyxy']
  with np.load(record['camera'],allow_pickle=False) as z:
   K=z['K'][:t].copy();K[:,0,2]-=x0;K[:,1,2]-=y0;camera=camera_from_scene_world(z['camera_location_unreal_cm'][:t],z['camera_yaw_pitch_roll_deg'][:t]);times=z['timestamps'][:t].copy()
  ranks=[]
  for source in scene:
   ref=body_motion_reference(source['body']);anim=load_animation_frames(source['motion'],ids,ref.start_frame);spec=models[anim['gender']];model_key=(anim['gender'],len(anim['betas']));model=model_cache.get(model_key)
   if model is None:model=build_model(spec,len(anim['betas']),3,'cpu');model_cache[model_key]=model
   vertices,_=generate_animation_geometry(model,anim,'cpu');world=body_motion_to_scene_world(vertices,source['body']);points=_sparse_surface(mapping,world).numpy() @ np.swapaxes(camera[ids,:3,:3],-1,-2)+camera[ids,None,:3,3];q=points @ np.swapaxes(K[ids],-1,-2);uv=q[...,:2]/points[...,2:];inside=(points[...,2]>0)&(uv[...,0]>=0)&(uv[...,0]<x1-x0)&(uv[...,1]>=0)&(uv[...,1]<y1-y0);ranks.append((float(inside.mean()),source,uv))
  ranks.sort(key=lambda x:x[0],reverse=True);fraction,source,uv=ranks[0]
  if fraction<.8 or (len(ranks)>1 and fraction-ranks[1][0]<.15) or source['clip_id'] in seen:
   rejected.append({**item,'reason':'Reference correspondence ambiguous or duplicate','reference_fraction':fraction,'second_fraction':ranks[1][0] if len(ranks)>1 else None});continue
  seen.add(source['clip_id']);identity=item['sequence']+'_'+source['body']['Body'];metadata={k:source[k] for k in ['clip_id','source_motion_id','recording_id','person_group_id','person_id','camera_group_id','motion','motion_sha256']}
  matched.append({**item,**metadata,'sample_inside_fraction':fraction,'reference_gender':source['gender'],'candidate_id':identity,'reference_body':source['body']['Body']})
  cap=cv2.VideoCapture(record['video']);tiles=[]
  for k,fid in enumerate(ids):
   cap.set(cv2.CAP_PROP_POS_FRAMES,int(fid));ok,im=cap.read();assert ok;tile=im[y0:y1,x0:x1].copy()
   for pixel in uv[k]:
    if np.isfinite(pixel).all() and 0<=pixel[0]<tile.shape[1] and 0<=pixel[1]<tile.shape[0]:cv2.circle(tile,tuple(np.rint(pixel).astype(int)),1,(50,255,50),-1)
   tile=cv2.resize(tile,(240,400));cv2.putText(tile,identity[:28]+' f'+str(fid),(4,16),0,.35,(0,255,255),1);tiles.append(tile)
  cap.release();p=ASSET/'previews'/(identity+'_projection.jpg');cv2.imwrite(str(p),np.concatenate(tiles,1));matched[-1]['projection_preview']=str(p);matched[-1]['projection_preview_sha256']=sha256_file(p)
 js(ASSET/f'matched_candidates_{args.rank}.json',matched);js(ASSET/f'reference_rejections_{args.rank}.json',rejected);print(json.dumps({'matched':len(matched),'rejected':len(rejected)}))
def materialize(args):
 paths=ProjectPaths.load();cfg=json.loads((SOURCE_CONFIG).read_text());mapping,joints,weights,parts,topology=load_topology(cfg,paths,DATA)
 selected=json.loads((ASSET/'selection.json').read_text());review=json.loads((ASSET/'projection_review.json').read_text())
 assert review['approved'] and review['selection_sha256']==sha256_file(ASSET/'selection.json')
 records={x['clip_id']:x for x in sources()};models={g:inspect_model(g,p) for g,p in find_gendered_models(paths.assets_root/'body_models/smplx_v1_1').items()}
 base=json.loads((ROOT/'configs/experiments/rgb_demo_debug.json').read_text());rows=[]
 receipt=DATA/'manifests'/f'inputs_worker_{args.rank}.json';previous=json.loads(receipt.read_text()) if ALLOW_RESUME and receipt.exists() else [];previous={r['candidate_id']:r for r in previous}
 for item in selected[args.rank::args.workers]:
  source=records[item['clip_id']];record=source['scene_record'];t=item['frames'];ident=item['candidate_id'];x0,y0,x1,y1=item['roi_xyxy']
  if ident in previous:
   row=previous[ident]
   if row['projection_review_sha256']!=sha256_file(ASSET/'projection_review.json'):raise ValueError('Review changed during materialization resume')
   for key in ['video','camera','labels']:
    if sha256_file(row[key])!=row[key+'_sha256']:raise ValueError('Prepared asset changed during resume')
   rows.append(row);continue
  video=DATA/'videos'/(ident+'.avi');video.parent.mkdir(parents=True,exist_ok=True)
  cap=cv2.VideoCapture(record['video']);writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'FFV1'),30.,(x1-x0,y1-y0));assert writer.isOpened()
  for i in range(t):
   ok,im=cap.read();assert ok;writer.write(im[y0:y1,x0:x1])
  cap.release();writer.release()
  with np.load(record['camera'],allow_pickle=False) as z:
   K=z['K'][:t].copy();K[:,0,2]-=x0;K[:,1,2]-=y0;camera=camera_from_scene_world(z['camera_location_unreal_cm'][:t],z['camera_yaw_pitch_roll_deg'][:t]);times=z['timestamps'][:t].copy()
  times-=times[0];cp=DATA/'camera'/(ident+'.npz');cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,K=K.astype(np.float32),T_camera_from_world=camera.astype(np.float32),image_size=np.tile([x1-x0,y1-y0],(t,1)),timestamps=times,frame_ids=np.arange(t))
  ref=body_motion_reference(source['body']);anim=load_animation_frames(source['motion'],np.arange(t),ref.start_frame);spec=models[anim['gender']];model=build_model(spec,len(anim['betas']),t,'cuda');vertices,_=generate_animation_geometry(model,anim,'cuda');world=body_motion_to_scene_world(vertices,source['body']);sparse=_sparse_surface(mapping,world);first=torch.tensor(camera[0],dtype=torch.float32);sparse=sparse @ first[:3,:3].T+first[:3,3];root=torch.einsum('n,tnc->tc',weights,sparse)
  labels=MotionLabels(sparse,torch.ones(t,595,dtype=torch.bool),root,torch.ones(t,dtype=torch.bool),torch.einsum('jn,tnc->tjc',joints,sparse),torch.ones(t,21,dtype=torch.bool));lp=DATA/'labels'/(ident+'.npz');save_motion_labels(labels,lp,torch.arange(t),overwrite=ALLOW_RESUME)
  front=copy.deepcopy(base);front.update(camera_file=str(cp),camera_source='benchmark_known_camera',frame_root=str(DATA/'frames'/ident),maximum_frames=t,person_id=item['person_id'],source_group=item['source_group'],allow_diagnostic_camera=False,vitpose_batch_size=8,dense_batch_size=8,feature_batch_size=4)
  fp=ASSET/'frontend'/(ident+'.json');js(fp,front)
  row={**{k:item[k] for k in ['clip_id','source_group','split','source_motion_id','recording_id','person_group_id','person_id','camera_group_id','candidate_id','frames','roi_xyxy']},'dataset':'BEDLAM','video':str(video),'video_sha256':sha256_file(video),'camera':str(cp),'camera_sha256':sha256_file(cp),'labels':str(lp),'labels_sha256':sha256_file(lp),'frontend_config':str(fp),'motion_sha256':source['motion_sha256'],'model_sha256':sha256_file(spec.path),'projection_review_verified':True,'projection_review_kind':review.get('review_kind','human_preview'),'projection_review_sha256':sha256_file(ASSET/'projection_review.json'),'training_ready':False,'diagnostic_only':False,'formal_benchmark':False,'readiness_level':'real_rgb_internal_pilot_labels_prepared'}
  row['readiness_level']=review.get('readiness_level',row['readiness_level']);row['source_rendering_batch']=record['source_rendering_batch'];row['source_total_frames']=record['frames'];row['start_frame']=0;row['stop_frame']=t;row['fps']=30.0;row['body_model_official_version_verified']=False
  rows.append(row);js(DATA/'manifests'/f'inputs_worker_{args.rank}.json',rows);del model;torch.cuda.empty_cache()
  print(json.dumps({'candidate':ident,'stage':'labels_and_rgb_prepared'}),flush=True)
 js(DATA/'manifests'/f'inputs_worker_{args.rank}.json',rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['screen','associate','materialize'],required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args();torch.set_num_threads(2)
 if a.stage=='screen':screen(a)
 elif a.stage=='associate':associate(a)
 else:materialize(a)
if __name__=='__main__':main()
