"""Source-disjoint BEDLAM target-identity repair. No TTT or reconstruction scores."""
from pathlib import Path
import argparse,hashlib,json,sys,os,re
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import cv2
from motionttt.paths import ProjectPaths,rebase_dataset_references
from motionttt.data.manifests import GROUP_KEYS,connected_source_groups
from motionttt.data.body_projection import find_gendered_models,inspect_model,load_animation_frames,build_model,generate_animation_geometry
from motionttt.data.scene_geometry import body_motion_reference,body_motion_to_scene_world,camera_from_scene_world,project_scene_points
from motionttt.evaluation.paper_protocol import body_geometry,map_points
RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1'
OUT=RUN/'data/new_source_repair'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def read(p):return rebase_dataset_references(json.loads(Path(p).read_text()))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def ref(p):return dict(path=str(p),sha256=sha(p))
def actor(m):return '/'.join(str(m).split('/')[:2])
def history():
 inv=read(ROOT/'assets/preparation/pose_unseen_inventory_20261007.json')
 paths={Path(p) for p in inv['used_manifests']}
 paths.update(DATA.glob('prepared/*/manifests/clips.jsonl'))
 paths.update(DATA.glob('versions/*/prepared/manifests/clips.jsonl'))
 rows=[];refs=[]
 for p in sorted(paths):
  if not p.exists():continue
  rr=[rebase_dataset_references(json.loads(l)) for l in p.read_text().splitlines() if l.strip()]
  rows.extend(rr);refs.append(dict(**ref(p),rows=len(rr)))
 known={k:set() for k in [*GROUP_KEYS,'motion_sha256','AMASS_actor_prefix']}
 for r in rows:
  for k in GROUP_KEYS:
   if r.get(k):known[k].add(str(r[k]))
  if r.get('motion_sha256'):known['motion_sha256'].add(r['motion_sha256'])
  if r.get('source_motion_id'):known['AMASS_actor_prefix'].add(actor(r['source_motion_id']))
 return known,refs
def plan():
 path=OUT/'qualification_plan.json'
 if path.exists():
  d=read(path)
  if d['source_script']['sha256']!=sha(__file__):raise ValueError('Repair source changed; explicit new version required')
  return d
 oldpath=ROOT/'assets/preparation/extension_20261009/plan.json';old=read(oldpath)
 known,manifests=history();rows=[];rejected=[]
 source_manifest=DATA/'versions/formal_v1/manifests/sequences.jsonl'
 source_rows=[readline for readline in (rebase_dataset_references(json.loads(l)) for l in source_manifest.read_text().splitlines())]
 historic_recording_ids=known['recording_id']|known['camera_group_id']
 known_raw_video_sha={x['video_sha256'] for x in source_rows if x['source_rendering_batch']+'/'+x['sequence'] in historic_recording_ids}
 for c in old['candidates']:
  source=c['source'];identity=source['sequence']+'/'+c['body']
  flat=dict(source_motion_id=c['source_motion_id'],motion_sha256=c['motion_sha256'],
      person_group_id=c['body'].rsplit('_',1)[0],recording_id=source['source_rendering_batch']+'/'+source['sequence'],
      camera_group_id=source['source_rendering_batch']+'/'+source['sequence'],AMASS_actor_prefix=actor(c['source_motion_id']))
  conflicts=[k for k,v in flat.items() if str(v) in known[k]]
  if source['video_sha256'] in known_raw_video_sha:conflicts.append('raw_video_content')
  row=dict(candidate=c,identity=identity,selection_sha256=digest(identity),**flat)
  if conflicts:rejected.append(dict(row,conflicts=conflicts))
  else:rows.append(row)
 rows.sort(key=lambda x:x['selection_sha256'])
 groups=connected_source_groups(rows,keys=(*GROUP_KEYS,'motion_sha256','AMASS_actor_prefix'))
 for i,r in enumerate(rows):r['source_group']=groups[i];r['ordinal']=i
 d=dict(schema='paper_new_source_target_repair_v1',source_script=ref(Path(__file__)),source_plan=ref(oldpath),
     historical_manifests=manifests,all_observed_recording_camera_keys_excluded=True,
     same_raw_video_content_excluded=True,historical_recordings=len(known['recording_id']),historical_rows_reference_only=True,
     rows=rows,rejected=rejected,eligible=len(rows),independent_connected_components=len(set(groups.values())),
     maximum_sources=7,clip_length=120,keep_short=True,frames_for_correspondence_rule='[0,T//2,T-1], T=min(120, source frames)',
     selection='SHA256(full sequence/body), one accepted candidate per connected source component, at most7; no reconstruction-quality score used',
     gates='OfficialBody-name exact join; source-frame/start-frame mapping; actual three-time RGB/GT projection inspection; separate native detector target association',
     GT_policy='GT is used only for offline target/camera/time qualification, never copied to online2D/3D observations.',
     pretrained_overlap_verified=False,TTT_predictions_generated=False,old_sealed84_unchanged=True)
 write(path,d);return d
def project(limit):
 d=plan();torch.set_num_threads(2)
 sources={n:ref(ROOT/n) for n in ['motionttt/data/body_projection.py','motionttt/data/scene_geometry.py','motionttt/data/preparation.py']}
 models={g:inspect_model(g,p) for g,p in find_gendered_models(ROOT/'assets/body_models/smplx_v1_1').items()}
 mapping,_,_,geometry=body_geometry()
 for row in d['rows'][:limit]:
  c=row['candidate'];source=c['source'];folder=OUT/'projection'/('c'+str(row['ordinal']).zfill(3));folder.mkdir(parents=True,exist_ok=True)
  receipt=folder/'export.json'
  if receipt.exists():
   old=read(receipt)
   if old['plan_sha256']!=sha(OUT/'qualification_plan.json'):raise ValueError('Projection plan binding changed')
   if sha(old['sheet']['path'])!=old['sheet']['sha256']:raise ValueError('Projection sheet changed')
   print('VERIFIED',row['identity'],flush=True);continue
  scene=read(source['scene']);body=[x for x in scene['bodies'] if x['Body']==c['body']]
  if len(body)!=1:raise ValueError('Official Body row is not unique')
  body=body[0];reference=body_motion_reference(body)
  if str(reference.relative_path)!=c['relative_path']:raise ValueError('Official body-name/motion path join differs')
  motion=DATA/'raw/motions/selected'/c['relative_path']
  if sha(motion)!=c['motion_sha256']:raise ValueError('Motion asset identity differs')
  with np.load(source['camera'],allow_pickle=False) as z:
   if len(z['K'])!=int(source['frames']):raise ValueError('Declared source/camera frame count mismatch')
   T=min(d['clip_length'],len(z['K']));ids=np.array([0,T//2,T-1],np.int64)
   K=z['K'][ids].copy();camera=camera_from_scene_world(z['camera_location_unreal_cm'][ids],z['camera_yaw_pitch_roll_deg'][ids])
   times=z['timestamps'][ids].copy();sizes=z['image_size'][ids].copy()
  anim=load_animation_frames(motion,ids,reference.start_frame)
  spec=models[anim['gender']];model=build_model(spec,len(anim['betas']),3,'cpu')
  vertices,joints=generate_animation_geometry(model,anim,'cpu')
  world=body_motion_to_scene_world(vertices,body);sparse=map_points(world,mapping)
  uv,depth,valid=project_scene_points(sparse,camera,K)
  cap=cv2.VideoCapture(source['video']);raw=[]
  for k,t in enumerate(ids):
   cap.set(cv2.CAP_PROP_POS_FRAMES,int(t));ok,image=cap.read()
   if not ok:raise ValueError('Source RGB frame missing')
   if tuple(sizes[k])!=(image.shape[1],image.shape[0]):raise ValueError('Native RGB orientation/image size differs from camera')
   raw.append(image)
  cap.release()
  from PIL import Image,ImageDraw
  from render_motion_demo import fit,font
  cw,ch=640,400;sheet=Image.new('RGB',(3*cw,3*ch+120),'white');draw=ImageDraw.Draw(sheet)
  draw.text((10,8),'OFFICIAL TARGET IDENTITY / CAMERA / TIME AUDIT ONLY',font=font(23),fill='black')
  draw.text((10,42),row['identity'],font=font(17),fill='black')
  draw.text((10,72),'Raw RGB / GT X-ray projection / audit-only GT-derived zoom. No TTT prediction or online GT observation.',font=font(16),fill='black')
  insidefractions=[];bboxes=[]
  for i,(image,pixels,positive) in enumerate(zip(raw,uv,valid)):
   inside=positive&(pixels[:,0]>=0)&(pixels[:,0]<image.shape[1])&(pixels[:,1]>=0)&(pixels[:,1]<image.shape[0])
   insidefractions.append(float(inside.mean()))
   overlay=image.copy()
   for point in pixels[inside]:cv2.circle(overlay,tuple(np.rint(point).astype(int)),2,(20,255,20),-1)
   bbox=None
   if inside.any():
    lo=pixels[inside].min(0);hi=pixels[inside].max(0);pad=np.maximum((hi-lo)*.15,20)
    x0,y0=np.maximum(np.floor(lo-pad).astype(int),0);x1,y1=np.minimum(np.ceil(hi+pad).astype(int),[image.shape[1],image.shape[0]])
    bbox=[int(x0),int(y0),int(x1),int(y1)]
    cv2.rectangle(overlay,(x0,y0),(x1-1,y1-1),(0,255,255),2);zoom=overlay[y0:y1,x0:x1]
   else:zoom=np.full((200,200,3),255,np.uint8);cv2.putText(zoom,'NO IN-FRAME GT',(5,90),0,.5,(0,0,255),1)
   bboxes.append(bbox)
   for j,a in enumerate([image,overlay,zoom]):
    x=i*cw;y=120+j*ch
    label=f'video f{ids[i]} / motion f{anim["source_frame_ids"][i]} / t{times[i]:.3f}s / '+['RAW','GT projection','audit-only zoom'][j]
    draw.text((x+6,y+4),label,font=font(14),fill='black')
    rgb=cv2.cvtColor(a,cv2.COLOR_BGR2RGB)
    sheet.paste(fit(rgb,(cw,ch-36),bg=(245,245,245)),(x,y+30))
  imagepath=folder/'official_target_three_times.jpg';sheet.save(imagepath,quality=96)
  write(receipt,dict(schema='official_BEDLAM_target_projection_audit_v1',complete=True,approved=False,
    actual_image_inspection=False,plan_sha256=sha(OUT/'qualification_plan.json'),candidate=row,
    sheet=ref(imagepath),video=ref(Path(source['video'])),camera=ref(Path(source['camera'])),scene=ref(Path(source['scene'])),
    motion=ref(motion),official_body_row=body,reference_start_frame=reference.start_frame,
    video_frame_ids=ids.tolist(),motion_frame_ids=anim['source_frame_ids'].tolist(),timestamps=times.tolist(),
    in_frame_sparse_fraction=insidefractions,audit_zoom_boxes=bboxes,body_model=ref(spec.path),
    model_official_identity_verified=False,coordinate_source_files=sources,topology=geometry,
    GT_used_only_for_offline_correspondence=True,GT_derived_zoom_is_not_online_bbox=True,
    online_observations_generated=False,TTT_predictions_generated=False,metrics_read=False))
  print('PROJECTED',row['identity'],insidefractions,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['plan','project']);p.add_argument('--limit',type=int,default=1);a=p.parse_args()
 os.environ['CUDA_VISIBLE_DEVICES']=''
 if a.stage=='plan':print(json.dumps({k:v for k,v in plan().items() if k in ['eligible','independent_connected_components','historical_recordings']},indent=2))
 else:project(a.limit)
