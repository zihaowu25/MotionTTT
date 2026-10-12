"""Decode and validate namespaced BEDLAM video/camera/scene sources.

Never changes the pilot manifests. Ingestion also checks official motion CRCs.
"""
from pathlib import Path
import argparse, concurrent.futures, csv, json, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from motionttt.data.bedlam import scene_groups
from motionttt.data.manifests import sha256_file,write_jsonl
from motionttt.paths import ProjectPaths
from motionttt.data.motion_assets import ingest_motion_archive
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM')
OUT=DATA/'versions/formal_v1'
def js(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def process(batch):
 cv2.setNumThreads(1)
 raw=DATA/'raw/formal_v1';destination=OUT/'manifests/batches'/(batch+'.json')
 if destination.exists():
  cached=json.loads(destination.read_text())
  if cached.get('camera_protocol_version')==2:return cached
 metadata=raw/'scene_metadata'/batch;tables=list(metadata.rglob('be_seq.csv'))
 if len(tables)!=1:raise ValueError('Expected one scene table: '+batch)
 groups=scene_groups(tables[0]);cameras={p.stem[:-7]:p for p in metadata.rglob('*_camera.csv')}
 rows=[];failures=[]
 for video in sorted((raw/'videos'/batch).rglob('*.mp4')):
  native=video.stem;ident=batch+'__'+native
  try:
   group=groups[native]
   with cameras[native].open() as f:camera_rows=list(csv.DictReader(f))
   cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);width=int(cap.get(3));height=int(cap.get(4));pts=[]
   while True:
    ok,_=cap.read()
    if not ok:break
    pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
   cap.release();count=len(pts)
   ids=np.array([int(r['name'].rsplit('_',1)[1].split('.')[0]) for r in camera_rows])
   if count!=len(camera_rows) or count!=group['declared_frames'] or not np.array_equal(ids,np.arange(count)):raise ValueError('RGB/camera/declared length mismatch')
   if not np.isclose(fps,30,atol=1e-6) or not np.all(np.diff(pts)>0):raise ValueError('Invalid frame rate or PTS')
   error=float(np.max(np.abs(np.array(pts)-ids/fps)))
   if error>=1e-4:raise ValueError('PTS drift')
   lens=np.array([[float(r[k]) for k in ['focal_length','sensor_width','sensor_height','hfov']] for r in camera_rows])
   upright_portrait='closeup' in batch
   if upright_portrait and (width,height)!=(720,1280):raise ValueError('Unexpected closeup video orientation')
   original_sensor_width=lens[:,1].copy()
   if upright_portrait:lens[:,[1,2]]=lens[:,[2,1]]
   K=np.zeros((count,3,3));K[:,0,0]=lens[:,0]/lens[:,1]*width;K[:,1,1]=lens[:,0]/lens[:,2]*height;K[:,0,2]=width/2;K[:,1,2]=height/2;K[:,2,2]=1
   native_width=height if upright_portrait else width
   fov=native_width/(2*np.tan(np.deg2rad(lens[:,3])/2));native_fx=lens[:,0]/original_sensor_width*native_width;fov_error=float(np.max(np.abs(native_fx-fov)/fov))
   if fov_error>=1e-3:raise ValueError('Intrinsic FOV mismatch')
   loc=np.array([[float(r[k]) for k in ['x','y','z']] for r in camera_rows]);rot=np.array([[float(r[k]) for k in ['yaw','pitch','roll']] for r in camera_rows])
   if upright_portrait:rot[:,2]-=90.0
   cp=OUT/'processed/camera'/(ident+'.npz');sp=OUT/'processed/scene'/(ident+'.json');cp.parent.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(cp,K=K,timestamps=np.array(pts),frame_ids=ids,image_size=np.tile([width,height],(count,1)),camera_location_unreal_cm=loc,camera_yaw_pitch_roll_deg=rot)
   js(sp,group)
   rows.append({'sequence':ident,'native_sequence':native,'source_rendering_batch':batch,'video':str(video),'video_sha256':sha256_file(video),'camera':str(cp),'camera_sha256':sha256_file(cp),'scene':str(sp),'scene_sha256':sha256_file(sp),'frames':count,'fps':fps,'image_size':[width,height],'body_instances':len(group['bodies']),'max_pts_error_seconds':error,'intrinsic_fov_relative_error':fov_error,'camera_protocol_version':2,'upright_portrait_mp4':upright_portrait,'native_render_to_video_rotation_deg':90 if upright_portrait else 0,'camera_motion_translation_cm':float(np.linalg.norm(loc[-1]-loc[0])),'camera_motion_angle_deg':float(np.linalg.norm(rot[-1]-rot[0])),'split':'unassigned','training_ready':False,'has_body_motion_parameters':False})
  except Exception as e:failures.append({'batch':batch,'sequence':native,'error_type':type(e).__name__,'reason':str(e)})
 result={'batch':batch,'camera_protocol_version':2,'records':rows,'failures':failures};js(destination,result);print(json.dumps({'batch':batch,'validated_sequences':len(rows),'failures':len(failures)}),flush=True);return result
class VersionPaths:
 def __init__(self):self.base=ProjectPaths.load()
 def dataset(self,name):
  if name!='BEDLAM':raise ValueError(name)
  return OUT
 def asset(self,name):return self.base.asset('preparation/formal_v1/'+name)
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--stage',choices=['cameras','motions'],required=True);a=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 if a.stage=='cameras':
  acquisition=json.loads((DATA/'manifests/formal_v1/acquisition_report.json').read_text());batches=sorted({x['batch'] for x in acquisition['results']})
  with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:results=list(pool.map(process,batches))
  records=[r for x in results for r in x['records']];failures=[r for x in results for r in x['failures']]
  write_jsonl(OUT/'manifests/sequences.jsonl',records,overwrite=True)
  js(OUT/'manifests/camera_validation.json',{'sequences':len(records),'batches':len(batches),'frames':sum(r['frames'] for r in records),'body_instances':sum(r['body_instances'] for r in records),'failures':failures,'all_sources_valid':not failures,'training_ready':False,'formal_benchmark':False})
 else:
  motion_link=OUT/'raw/motions';motion_link.parent.mkdir(parents=True,exist_ok=True)
  if not motion_link.exists():motion_link.symlink_to(DATA/'raw/motions',target_is_directory=True)
  report=ingest_motion_archive(VersionPaths(),motion_link/'gendered_ground_truth.zip',max_selected_bytes=16*1024**3)
  print(json.dumps({k:v for k,v in report.items() if k not in ['missing_resources','invalid_resources']}))
  if not report['motion_assets_ready']:raise RuntimeError('Motion resources incomplete; see report')
if __name__=='__main__':main()
