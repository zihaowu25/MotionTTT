"""CPU RGB-only tracking prototype for a fixed official BEDLAM target audit.

Detection sees only RGB. GT may later confirm an RGB track's identity in a
separate offline review; no projected GT UV/boxes are serialized as model input.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time,collections
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1'
OUT=RUN/'data/new_source_repair'
os.environ.setdefault('YOLO_CONFIG_DIR',str(OUT/'ultralytics_cpu'))
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch,cv2
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def ref(p):return dict(path=str(p),sha256=sha(p))
def detect(case,threads):
 from ultralytics import YOLO
 import ultralytics
 from motionttt.experiments.gem.inference import forbid_labels
 plan_path=OUT/'qualification_plan.json';plan=read(plan_path);row=plan['rows'][int(case[1:])]
 source=row['candidate']['source'];T=min(plan['clip_length'],int(source['frames']))
 folder=OUT/'rgb_tracking'/case;folder.mkdir(parents=True,exist_ok=True)
 weights=ROOT.parent/'open-source/DuoMo/data/third_party/yolo/yolov8x.pt'
 tracker=Path(ultralytics.__file__).parent/'cfg/trackers/bytetrack.yaml'
 config=dict(confidence=.15,imgsz=640,classes=[0],tracker='bytetrack.yaml',device='cpu',threads=threads,
   target_selection='None during detection; retain all RGB tracks',interpolated_boxes_are_observations=False)
 binding=dict(source_script=ref(Path(__file__)),qualification_plan=ref(plan_path),yolo_checkpoint=ref(weights),
    tracker_configuration=ref(tracker),ultralytics_version=ultralytics.__version__,RGB_video=dict(path=source['video'],sha256=source['video_sha256']),config=config)
 out=folder/'detector_tracks.json'
 if out.exists():
  d=read(out)
  if d['binding']!=binding:raise ValueError('RGB tracking source/config differs; migrate explicitly')
  print('VERIFIED',out);return
 torch.set_num_threads(threads);torch.manual_seed(11)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 model=YOLO(str(weights));cap=cv2.VideoCapture(source['video']);rows=[];start=time.monotonic()
 with forbid_labels():
  for frame in range(T):
   ok,image=cap.read()
   if not ok:raise ValueError('Missing RGB source frame')
   result=model.track(image,persist=True,tracker=str(tracker),classes=[0],conf=.15,
       device='cpu',imgsz=640,verbose=False)[0]
   det=[]
   boxes=result.boxes
   ids=boxes.id.detach().cpu().tolist() if boxes.id is not None else [None]*len(boxes)
   for box,confidence,identity in zip(boxes.xyxy.detach().cpu().numpy(),boxes.conf.detach().cpu().numpy(),ids):
    if not np.isfinite(box).all():raise ValueError('Nonfinite RGB box')
    det.append(dict(track_id=int(identity) if identity is not None else None,xyxy=box.tolist(),confidence=float(confidence)))
   rows.append(dict(frame_id=frame,detections=det))
   if (frame+1)%20==0:print('RGB_TRACKED',frame+1,T,round(time.monotonic()-start,1),flush=True)
 cap.release()
 tracks={}
 for r in rows:
  for d in r['detections']:
   if d['track_id'] is None:continue
   tr=tracks.setdefault(str(d['track_id']),[]);tr.append(dict(frame_id=r['frame_id'],**d))
 if sha(source['video'])!=source['video_sha256']:raise ValueError('Raw source video identity changed')
 summary={k:dict(count=len(v),first_frame=v[0]['frame_id'],last_frame=v[-1]['frame_id'],
     detected_frame_ids=[r['frame_id'] for r in v],mean_confidence=float(np.mean([r['confidence'] for r in v]))) for k,v in tracks.items()}
 write(out,dict(schema='RGB_only_target_track_probe_v1',complete=True,binding=binding,case=case,
   official_candidate_identity=row['identity'],frames=T,rows=rows,tracks=summary,seconds=time.monotonic()-start,
   labels_loaded=False,GT_boxes_loaded=False,GT_UV_loaded=False,TTT_predictions_generated=False,
   target_track_id=None,target_identity_manually_confirmed=False,missing_frames_not_promoted_to_observations=True))
 print('RGB_TRACK_COMPLETE',len(tracks),round(time.monotonic()-start,1),flush=True)
def export(case):
 from PIL import Image,ImageDraw
 from render_motion_demo import fit,font
 folder=OUT/'rgb_tracking'/case;p=folder/'detector_tracks.json';d=read(p)
 plan=read(OUT/'qualification_plan.json');row=plan['rows'][int(case[1:])];source=row['candidate']['source'];T=d['frames']
 frames=sorted(set(np.linspace(0,T-1,12).round().astype(int).tolist()))
 colors=[(250,50,50),(50,220,80),(50,150,255),(255,220,0),(230,70,240),(0,230,230),(255,120,50),(180,220,100)]
 cap=cv2.VideoCapture(source['video']);paths=[]
 for page in range(0,len(frames),4):
  selected=frames[page:page+4];sheet=Image.new('RGB',(1280,2*410+85),'white');draw=ImageDraw.Draw(sheet)
  draw.text((8,8),'RGB-ONLY DETECTIONS AND TRACK IDS; NO GT TARGET SELECTION',font=font(21),fill='black')
  draw.text((8,40),row['identity'],font=font(14),fill='black')
  for j,t in enumerate(selected):
   cap.set(cv2.CAP_PROP_POS_FRAMES,int(t));ok,im=cap.read();assert ok
   for x in d['rows'][t]['detections']:
    identity=x['track_id'];box=np.rint(x['xyxy']).astype(int);color=colors[(identity or 0)%len(colors)]
    cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),color,2)
    cv2.putText(im,f'ID {identity} {x["confidence"]:.2f}',(box[0],max(20,box[1]-6)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
   x=(j%2)*640;y=85+(j//2)*410
   draw.text((x+8,y+4),f'video frame {t}',font=font(17),fill='black')
   sheet.paste(fit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),(640,375),bg=(245,245,245)),(x,y+30))
  q=folder/f'RGB_tracks_ordered_{page//4:02d}.jpg';sheet.save(q,quality=97);paths.append(dict(**ref(q),frame_ids=selected))
 cap.release()
 write(folder/'RGB_track_export.json',dict(complete=True,tracking=ref(p),sheets=paths,actual_image_inspection=False,
     approved=False,target_track_id=None,GT_loaded=False,TTT_predictions_generated=False))
 print('RGB_TRACK_SHEETS',len(paths),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['detect','export'])
 p.add_argument('--case',default='c000');p.add_argument('--threads',type=int,default=8);a=p.parse_args()
 if a.stage=='detect':detect(a.case,a.threads)
 else:export(a.case)
