"""Matched masked input and root-centered geometry; oracle clearly diagnostic."""
from pathlib import Path
import argparse,json,sys
import av,cv2,numpy as np,torch
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from motionttt.data.clip_dataset import load_observation_bundle

def panel(mesh,gt,extent,title,subtitle,color):
 out=np.full((320,300,3),248,np.uint8)
 def draw(points,c):
  xy=points[:,[0,1]].copy();xy[:,1]*=-1;xy=xy*(130/extent)+np.array([150,175]);ok=np.isfinite(xy).all(-1)
  for p in xy[ok].astype(int):
   if 0<=p[0]<300 and 30<=p[1]<310:cv2.circle(out,tuple(p),1,c,-1,cv2.LINE_AA)
 draw(gt,(40,160,60));draw(mesh,color);cv2.putText(out,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA);cv2.putText(out,subtitle,(8,38),cv2.FONT_HERSHEY_SIMPLEX,.4,(20,20,20),1,cv2.LINE_AA);return out

def encode(path,frames):
 with av.open(str(path),'w') as c:
  s=c.add_stream('libx264',rate=30);s.width=frames[0].shape[1];s.height=frames[0].shape[0];s.pix_fmt='yuv420p';s.options={'crf':'18','preset':'fast'}
  for i,img in enumerate(frames):
   f=av.VideoFrame.from_ndarray(img,format='rgb24');f.pts=i;f.time_base=Fraction(1,30)
   for packet in s.encode(f):c.mux(packet)
  for packet in s.encode():c.mux(packet)
def main():
 out=d.OUT;plan=json.loads((out/'plan.json').read_text());lookup={j['task_id']:j for j in plan['jobs']};records=[json.loads(p.read_text()) for p in (out/'cases').glob('*/diagnostics.json')];records=[r for r in records if r['split']=='validation' and r['status']=='complete' and r['base_metrics']['erased_pve_mm'] is not None];records.sort(key=lambda r:r['base_metrics']['erased_pve_mm']-r['variants']['self_lr10']['trace'][-1]['metrics']['erased_pve_mm']);chosen=records[:3]+records[-3:];dest=out/'visual_review';dest.mkdir(exist_ok=True);cards=[];review=[]
 for no,r in enumerate(chosen):
  job=lookup[r['task_id']];row=job['row'];folder=out/'cases'/r['task_id'];obs=load_observation_bundle(row['observations']);static=np.load(folder/'static.npz');gt=static['gt_centered_mesh'];meshes=[static['centered_mesh'],np.load(folder/'self_lr10.npz')['centered_mesh'],np.load(folder/'oracle_normmatched_lr10.npz')['centered_mesh']];rotation=obs.T_camera_from_world[0,:3,:3].numpy();gt=gt@rotation.T;meshes=[m@rotation.T for m in meshes];extent=max(.5,float(np.max(np.abs(gt[:,:,:2]))),*(float(np.max(np.abs(m[:,:,:2]))) for m in meshes));rects=job['metadata']['pixel_plan']['deployment_rectangles'];frames=[]
  with av.open(row['video']) as c:rgb=[f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
  for t,image in enumerate(rgb):
   actual=image.copy();h,w=image.shape[:2]
   for rect in rects:
    if rect['first_frame']<=t<rect['stop_frame']:
     x0,y0,x1,y1=rect['xyxy'];actual[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]=0
   inputpanel=np.full((320,400,3),248,np.uint8);scale=min(400/actual.shape[1],225/actual.shape[0]);im=cv2.resize(actual,(round(actual.shape[1]*scale),round(actual.shape[0]*scale)));yy=55+(225-im.shape[0])//2;xx=(400-im.shape[1])//2;inputpanel[yy:yy+im.shape[0],xx:xx+im.shape[1]]=im;cv2.putText(inputpanel,'Masked RGB (prepared crop)',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1);cv2.putText(inputpanel,f'case {no+1} / frame {t}',(8,40),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1)
   columns=[inputpanel]
   for title,m,color,var in zip(['Static vs GT','Self x10 step 3 vs GT','3D DIAGNOSTIC x10 vs GT'],meshes,[(50,120,200),(190,60,170),(200,120,20)],[None,'self_lr10','oracle_normmatched_lr10']):
    pve=r['base_metrics']['erased_pve_mm'] if var is None else r['variants'][var]['trace'][-1]['metrics']['erased_pve_mm'];columns.append(panel(m[t],gt[t],extent,title,f'Erased PVE: {pve:.2f} mm',color))
   frames.append(np.concatenate(columns,1))
  video=dest/f'case_{no+1:02d}.mp4';encode(video,frames);times={0,len(frames)//3,2*len(frames)//3,len(frames)-1}
  for rect in rects:times.update([max(0,rect['first_frame']-1),rect['first_frame'],(rect['first_frame']+rect['stop_frame'])//2,rect['stop_frame']-1,min(len(frames)-1,rect['stop_frame'])])
  times=sorted(times)
  # Review actual encoded MP4 frames, not only pre-encode canvases.
  with av.open(str(video)) as c:decoded=[f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
  if len(decoded)!=len(frames):raise ValueError('Video lost frames')
  sheet=np.concatenate([decoded[t] for t in times],0);path=dest/f'case_{no+1:02d}_sheet.jpg';cv2.imwrite(str(path),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR));review.append({'case':no+1,'task_id':r['task_id'],'selection':'3 worst and 3 best fixed-lr10 validation gains; diagnostic extremes, not representative','decoded_frames':times,'sheet':str(path),'video':str(video),'sheet_sha256':d.sha256_file(path),'video_sha256':d.sha256_file(video)});cards.append(f'<section><h2>Case {no+1}: {r["task_id"]}</h2><video controls muted src="{video.name}"></video><p>Green reference; root-centered geometry. 3D diagnostic uses labels and is not deployable.</p><a href="{path.name}">Decoded boundary/uniform frames</a></section>')
 (dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1400px;margin:30px auto}video,img{width:100%}</style><h1>MotionTTT update diagnostics</h1><p>Selected extremes on validation. All panels share input; body geometry root-centered, first-camera orientation. Oracle is offline diagnostic only.</p>'+''.join(cards));d.write(dest/'export.json',{'cases':review,'review_status':'exported_not_yet_visually_reviewed'});print({'cases':len(review)})
if __name__=='__main__':main()
