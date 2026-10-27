"""Exact-camera white-clay motion overlays on actual deployment RGB.
Rendering only: immutable input meshes, native K/T, no alignment or pose edits.
"""
import argparse,ctypes,fcntl,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from render_motion_demo import Encoder,fit,font,sha,read,write,STEPS,primary,val,message
BG='#101824'
FG='#f1f5fa'

def text(im,xy,s,size=22,color=FG):
 ImageDraw.Draw(im).text(xy,s,font=font(size),fill=color)

class Perspective:
 def __init__(self):
  src=ROOT/'scripts/motion_overlay_raster.cpp'
  out=ROOT/'assets/runs/qualitative_overlay_v1';out.mkdir(parents=True,exist_ok=True)
  self.lib=out/'libmotion_overlay.so';receipt=self.lib.with_suffix('.json')
  with (out/'compile.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if not receipt.exists() or read(receipt).get('source_sha256')!=sha(src) or not self.lib.exists() or read(receipt).get('library_sha256')!=sha(self.lib):
    tmp=self.lib.with_name(self.lib.name+f'.{os.getpid()}.partial')
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
    tmp.replace(self.lib);write(receipt,dict(source_sha256=sha(src),library_sha256=sha(self.lib)))
  self.dll=ctypes.CDLL(str(self.lib));self.fn=self.dll.render_overlay_mesh
  ptr=ctypes.POINTER
  self.fn.argtypes=[ptr(ctypes.c_float),ptr(ctypes.c_float),ctypes.c_int,ptr(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr(ctypes.c_float),ptr(ctypes.c_ubyte),ptr(ctypes.c_ubyte)]
  self.fn.restype=None
 def render(self,v,faces,K,width,height):
  v=np.ascontiguousarray(v,dtype=np.float32);faces=np.ascontiguousarray(faces,dtype=np.int32);K=np.ascontiguousarray(K,dtype=np.float32)
  normals=np.zeros_like(v);tri=v[faces];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
  for j in range(3):np.add.at(normals,faces[:,j],norm)
  normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
  rgb=np.empty((height,width,3),dtype=np.uint8);mask=np.empty((height,width),dtype=np.uint8)
  p=lambda a,t:a.ctypes.data_as(ctypes.POINTER(t))
  self.fn(p(v,ctypes.c_float),p(normals,ctypes.c_float),len(v),p(faces,ctypes.c_int),len(faces),width,height,p(K,ctypes.c_float),p(rgb,ctypes.c_ubyte),p(mask,ctypes.c_ubyte))
  return rgb,mask

def compose(frame,mesh,mask,alpha):
 out=frame.copy();valid=mask>0
 out[valid]=np.rint(frame[valid].astype(float)*(1-alpha)+mesh[valid].astype(float)*alpha).clip(0,255).astype(np.uint8)
 # One-pixel contour at display resolution. No skeleton/pose modification.
 edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
 out[edge]=np.rint(out[edge].astype(float)*.25+np.array([39,72,102])*.75).astype(np.uint8)
 return out

class FrameSource:
 def __init__(self,desc,folder,n,ids):
  receipt=read(folder/'receipt.json')
  self.info=read(folder/'input.json') if (folder/'input.json').exists() else receipt.get('input',{})
  paths=self.info.get('rgb_paths') or receipt.get('rgb_paths') or desc.get('rgb_paths')
  self.paths=paths;self.capture=None;self.n=n;self.position=0;self.display_ids=ids.copy();self.description={}
  if paths and all(Path(x).exists() for x in paths):
   assert len(paths)==n
   self.description=dict(kind='audited_frame_files',paths=paths)
  else:
   vp=self.info.get('video') or self.info.get('video_path') or self.info.get('source_video') or desc.get('video') or desc.get('source_video')
   if not vp and desc.get('dataset')=='emdb':
    from motionttt.paths import rebase_dataset_references
    mp=ROOT.parent/'datasets/MotionTTT/EMDB/prepared/evaluation_v1'/desc['id']/'input_manifest.json'
    m=rebase_dataset_references(read(mp));vp=m['video'];assert sha(vp)==m['video_sha256']
    source=np.asarray(m['source_frame_ids'])
    assert len(source)==n
    assert np.array_equal(source,ids) or np.array_equal(ids,np.arange(n))
    self.display_ids=source;self.description.update(input_manifest_sha256=sha(mp))
   if not vp:raise FileNotFoundError('No actual RGB frames or verified carrier video')
   self.capture=cv2.VideoCapture(str(vp));assert self.capture.isOpened()
   self.description.update(kind='video_in_exact_input_order',video=str(vp),video_sha256=sha(vp))
  self.mask=None;mp=self.info.get('deployment_mask_path') or self.info.get('deployment_raster')
  if mp:
   with np.load(mp,allow_pickle=False) as z:
    self.mask=np.unpackbits(z['packed'],count=int(np.prod(z['shape']))).reshape(tuple(z['shape'])).astype(bool)
   assert len(self.mask)==n
   self.description.update(deployment_mask=str(mp),deployment_mask_sha256=sha(mp))
  self.pixel_hash=hashlib.sha256()
 def frame(self,t):
  if self.capture is not None:
   assert t>=self.position,'Video source must be read sequentially'
   frame=None
   while self.position<=t:
    ok,frame=self.capture.read();assert ok,('RGB decode failed',self.position);self.position+=1
  else:frame=cv2.imread(self.paths[t]);assert frame is not None,self.paths[t]
  frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
  if self.mask is not None:
   assert frame.shape[:2]==self.mask[t].shape
   frame[self.mask[t]]=0
  self.pixel_hash.update(frame.tobytes())
  return frame
 def close(self):
  if self.capture is not None:self.capture.release()

def wrap_lines(value,width,size):
 f=font(size);lines=[];line=''
 for word in str(value).split():
  test=(line+' '+word).strip()
  if line and f.getlength(test)>width:
   lines.append(line);line=word
  else:line=test
 if line:lines.append(line)
 return lines

def labels(metrics,k,key,label,dataset):
 msg,col=message(metrics,k,key,label)
 col={'#08734d':'#72e1b0','#ba3341':'#ff929a','#34495e':'#e2edf7','#444444':'#e0cfaa'}.get(col,col)
 lines=[(msg,col)]
 if dataset=='bedlam':
  clear=val(metrics,k,'PVE_C_Full_mm');allerr=val(metrics,k,'PVE_All_Full_mm')
  if clear is not None and allerr is not None:lines.append((f'Clear {clear:.2f} mm  |  All {allerr:.2f} mm','#d3dde8'))
 elif dataset=='emdb':lines.append(('Whole body; natural hidden-region accuracy unavailable','#d3dde8'))
 else:lines.append(('No 3D GT: overlay appearance is not an accuracy measure','#e6bf7a'))
 return lines

def load_predictions(folder):
 files={k:folder/f'k{k:02d}.npz' for k in STEPS};data={}
 for k,p in files.items():
  r=read(p.with_suffix('.json'))
  assert r.get('complete',True)
  if r.get('prediction_sha256'):assert sha(p)==r['prediction_sha256'],p
  with np.load(p,allow_pickle=False) as z:data[k]={q:z[q].copy() for q in ['vertices_world','root_world','faces','frame_ids','timestamps','K','T_camera_from_world']}
 base=data[0]
 for k,d in data.items():
  for q in ['root_world','faces','frame_ids','timestamps','K','T_camera_from_world']:assert np.array_equal(d[q],base[q]),(k,q)
  assert np.isfinite(d['vertices_world']).all()
 return files,data

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case-json',required=True);ap.add_argument('--folder',required=True);ap.add_argument('--output',required=True)
 ap.add_argument('--backbone',choices=['duomo','genmo'],required=True);ap.add_argument('--smoke-frame',type=int)
 ap.add_argument('--alpha',type=float,default=.68);ap.add_argument('--grid-width',type=int,default=2880);ap.add_argument('--max-image-edge',type=int,default=1600)
 a=ap.parse_args();assert 0<a.alpha<=1 and a.grid_width%6==0
 desc=read(a.case_json);folder=Path(a.folder);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 receipt=read(folder/'receipt.json');assert receipt['complete']
 files,data=load_predictions(folder);base=data[0];n=len(base['frame_ids'])
 times=base['timestamps'];dt=np.diff(times);fps=1/float(np.median(dt));assert np.allclose(dt,1/fps,rtol=1e-4,atol=1e-6)
 source=FrameSource(desc,folder,n,base['frame_ids']);metrics=read(folder/'metrics.json') if (folder/'metrics.json').exists() else {}
 dataset=desc.get('dataset','custom');key,label=primary(metrics,dataset)
 if dataset not in ['bedlam','emdb']:key,label=None,'3D accuracy unavailable'
 renderer=Perspective()
 binding=dict(kind='native_camera_RGB_white_mesh_overlay_v2',descriptor=desc,prediction_sha256={f'{k:02d}':sha(p) for k,p in files.items()},
  prediction_receipt_sha256=sha(folder/'receipt.json'),source=source.description,renderer_sha256=sha(__file__),raster_source_sha256=sha(ROOT/'scripts/motion_overlay_raster.cpp'),
  raster_library_sha256=sha(renderer.lib),metrics_sha256=sha(folder/'metrics.json') if metrics else None,
  alpha=a.alpha,grid_width=a.grid_width,max_image_edge=a.max_image_edge,projection='native K and T_camera_from_world; no fitting or recentering',
  perspective_correct_depth=True,scene_depth_occlusion=False,xray_overlay=True,pose_edits=False,smoothing=False,root_unchanged=True,fps=fps,frames=n,
  source_frame_ids=source.display_ids.tolist(),native_frame_ids=base['frame_ids'].tolist())
 manifest=out/'overlay_manifest.json'
 if manifest.exists() and a.smoke_frame is None:
  old=read(manifest)
  if old['binding']==binding and old['complete'] and all(sha(out/p)==h for p,h in old['files'].items()):print('VERIFIED_EXISTING',out,flush=True);return
  raise RuntimeError('Existing overlay binding differs; choose a new output version')
 videos=out/'videos';videos.mkdir(exist_ok=True);previews=out/'previews';previews.mkdir(exist_ok=True)
 start=time.time();enc={};cmp=None;outputfiles=[];checks={};maskstats={str(k):[] for k in STEPS}
 selected=sorted(set(int(np.clip(x,0,n-1)) for x in desc.get('display_frames',[0,n//2,n-1])))
 sequence=[int(np.clip(a.smoke_frame,0,n-1))] if a.smoke_frame is not None else range(n)
 prefix=a.backbone.upper()+'__'+desc['name']+'__s11'
 boundaries=[int(x) for x in desc.get('window_boundaries',[])]
 assert boundaries==sorted(set(boundaries)) and all(0<x<n for x in boundaries)
 window_note=str(desc.get('window_note') or desc.get('chunk_policy') or '')
 camera_note=str(desc.get('camera_note') or '')
 custom_windowed=bool(boundaries or camera_note)
 global_notes=[]
 if custom_windowed:
  global_notes+=['Independent 120-frame window adaptation; W reset per window. Output boundaries: '+('/'.join(map(str,boundaries)) or 'none')+'. No 3D GT.']
  global_notes+=wrap_lines('Camera: '+camera_note,a.grid_width-40,18) if camera_note else []
  global_notes+=wrap_lines(window_note,a.grid_width-40,18) if window_note else []
 grid_header=64+24*len(global_notes)
 if grid_header%2:grid_header+=1
 for t in sequence:
  frame=source.frame(t);H,W=frame.shape[:2];scale=a.max_image_edge/max(H,W);iw=max(2,round(W*scale)//2*2);ih=max(2,round(H*scale)//2*2)
  # Affine image resize applied equally to RGB and native projection.
  frame=cv2.resize(frame,(iw,ih),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
  resize=np.diag([iw/W,ih/H,1.]);K=resize@base['K'][t];T=base['T_camera_from_world'][t]
  tiles={};raw=Image.fromarray(frame)
  tilew=a.grid_width//3;tileh=900;imgh=738
  title=f'{a.backbone.upper()} | {desc["name"]} | frame {int(source.display_ids[t])} | {float(times[t]-times[0]):.2f}s'
  grid=Image.new('RGB',(a.grid_width,2*tileh+grid_header),BG);text(grid,(20,8),title,30)
  text(grid,(20,43),'Native camera mesh-on-RGB | same root/camera at every step | x-ray diagnostic: scene occluders not depth-tested',20,'#b9cbdc')
  for ni,note in enumerate(global_notes):text(grid,(20,69+24*ni),note,18,'#e6bf7a')
  if custom_windowed:
   idx=int(np.searchsorted(boundaries,t,side='right'));start_frame=([0]+boundaries)[idx]
   if t-start_frame<12:
    text(grid,(a.grid_width-800,10),'NEW OUTPUT WINDOW | independently reset W',25,'#ffaf69')
  else:idx,start_frame=0,0
  individual_notes=[]
  if custom_windowed:
   notesize=max(12,min(18,iw//40))
   for note in ['Independent 120-frame windows; W reset per window. No 3D GT.',
       'Output boundaries: '+('/'.join(map(str,boundaries)) or 'none'),
       'Camera: '+camera_note if camera_note else '',window_note]:
    if note:individual_notes+=wrap_lines(note,iw-32,notesize)
  individual_header=76+22*len(individual_notes)
  orig=Image.new('RGB',(tilew,tileh),BG);text(orig,(16,10),'ORIGINAL DEPLOYMENT RGB',26,'#d8e3ed');orig.paste(fit(frame,(tilew,imgh),bg=(16,24,36)),(0,48))
  text(orig,(16,799),'User video; no additional deployment masking' if custom_windowed else 'Artificial D stays black; natural scene unchanged',19)
  text(orig,(16,832),'Footer values: clip means; gain > 0 = improvement',19)
  grid.paste(orig,(0,grid_header))
  if not enc and a.smoke_frame is None:
   for k in STEPS:
    p=videos/(prefix+('__k00_BASELINE' if k==0 else f'__k{k:02d}_TTT')+'__RGB_OVERLAY.mp4')
    enc[k]=Encoder(p,iw,ih+individual_header+84,fps,p.with_suffix('.encode.log'));outputfiles.append(p)
   p=videos/(prefix+'__COMPARE_k00_k03_k05_k10_k20__RGB_OVERLAY.mp4');cmp=Encoder(p,a.grid_width,2*tileh+grid_header,fps,p.with_suffix('.encode.log'));outputfiles.append(p)
  for j,k in enumerate(STEPS,1):
   d=data[k];v=d['vertices_world'][t]@T[:3,:3].T+T[:3,3]
   mesh,mask=renderer.render(v,d['faces'],K,iw,ih);over=compose(frame,mesh,mask,a.alpha)
   maskstats[str(k)].append(dict(frame=int(t),pixels=int((mask>0).sum()),image_pixels=int(mask.size),touches_image_boundary=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())))
   tile=Image.new('RGB',(tilew,tileh),BG)
   name='FROZEN BASELINE' if k==0 else f'META + TTT  |  K = {k}'
   text(tile,(16,10),name,26,'#d8e3ed' if k==0 else '#ffbd79')
   tile.paste(fit(over,(tilew,imgh),bg=(16,24,36)),(0,48))
   for li,(line,col) in enumerate(labels(metrics,k,key,label,dataset)):text(tile,(16,799+li*33),line,20,col if col.startswith('#') else FG)
   status=read(folder/f'k{k:02d}.json').get('status','ready')
   if status not in ['ready','complete']:text(tile,(16,866),'FALLBACK TO FROZEN OUTPUT',16,'#ff9f9f')
   else:text(tile,(16,866),'No smoothing / pose correction / per-method alignment',16,'#9aafc3')
   grid.paste(tile,((j%3)*tilew,grid_header+(j//3)*tileh))
   page=Image.new('RGB',(iw,ih+individual_header+84),BG);text(page,(16,8),a.backbone.upper()+' | '+('Frozen baseline' if k==0 else f'Meta + TTT: {k} updates'),max(18,min(28,iw//26)))
   text(page,(16,43),f'{desc["name"]} | source frame {int(source.display_ids[t])} | {(times[t]-times[0]):.2f}s',max(13,min(21,iw//35)))
   for ni,note in enumerate(individual_notes):text(page,(16,70+22*ni),note,notesize,'#e6bf7a')
   page.paste(Image.fromarray(over),(0,individual_header))
   if custom_windowed and t-start_frame<12:
    tag=f'NEW OUTPUT WINDOW at source frame {int(source.display_ids[start_frame])}'
    band=ImageDraw.Draw(page);band.rectangle((0,individual_header,iw,individual_header+35),fill='#1b2530');text(page,(10,individual_header+6),tag,max(13,min(20,iw//38)),'#ffaf69')
   for li,(line,col) in enumerate(labels(metrics,k,key,label,dataset)):text(page,(16,ih+individual_header+9+li*28),line,max(12,min(20,iw//37)),col)
   if a.smoke_frame is None:enc[k].push(page)
  if a.smoke_frame is not None:
   p=previews/f'smoke_source_f{int(source.display_ids[t]):06d}.jpg';grid.save(p,quality=95);outputfiles.append(p)
  else:
   cmp.push(grid)
   if t in selected:
    p=previews/f'overlay_source_f{int(source.display_ids[t]):06d}.jpg';grid.save(p,quality=94);outputfiles.append(p)
  if t%20==0:print('OVERLAY_FRAME',t,n,flush=True)
 source.close()
 if a.smoke_frame is not None:
  write(out/'smoke_receipt.json',dict(binding=binding,frame=int(sequence[0]),mask_stats=maskstats,files={str(p.relative_to(out)):sha(p) for p in outputfiles}));print('SMOKE_READY',out,flush=True);return
 for e in enc.values():e.close()
 cmp.close()
 for p in outputfiles:
  if p.suffix!='.mp4':continue
  probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,duration,avg_frame_rate','-of','json',str(p)],text=True))['streams'][0]
  assert int(probe['nb_read_frames'])==n and probe['codec_name']=='h264'
  subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(p),'-f','null','-'],check=True,stdout=subprocess.DEVNULL)
  checks[str(p.relative_to(out))]=probe
 write(manifest,dict(complete=True,binding=binding,actual_RGB_pixel_stream_sha256=source.pixel_hash.hexdigest(),files={str(p.relative_to(out)):sha(p) for p in outputfiles},video_checks=checks,mask_stats=maskstats,decoded_all_frames=True,visual_review_pending=True,seconds=time.time()-start))
 print('OVERLAY_COMPLETE',out,flush=True)
if __name__=='__main__':main()

