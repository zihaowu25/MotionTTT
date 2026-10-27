"""White-clay comparison movies from sealed real prediction meshes.

No inference, geometry correction, per-method camera fitting, or GT selection.
"""
import argparse,ctypes,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
STEPS=[0,3,5,10,20]
COLORS=['#34495e','#1678b9','#1d9c78','#bd7412','#a84370']
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);q=p.with_suffix('.partial');q.write_text(json.dumps(v,indent=2));q.replace(p)
def font(n):return ImageFont.truetype(FONT,n)
def text(im,xy,s,size=22,color='#14253b'):
 ImageDraw.Draw(im).text(xy,s,font=font(size),fill=color)
def fit(array,size,bg=(244,246,248)):
 im=Image.fromarray(array);w,h=size;s=min(w/im.width,h/im.height);im=im.resize((max(1,round(im.width*s)),max(1,round(im.height*s))),Image.Resampling.LANCZOS)
 out=Image.new('RGB',size,bg);out.paste(im,((w-im.width)//2,(h-im.height)//2));return out
class Encoder:
 def __init__(self,path,w,h,fps,log):
  self.path=path;self.tmp=path.with_name(path.stem+'.partial.mp4');self.err=open(log,'wb')
  self.p=subprocess.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',f'{fps:.9f}','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(self.tmp)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.err)
 def push(self,im):self.p.stdin.write(np.asarray(im,dtype=np.uint8).tobytes())
 def close(self):
  self.p.stdin.close();code=self.p.wait();self.err.close()
  if code:raise RuntimeError(f'Encoding failed {self.path.name}, exit {code}')
  self.tmp.replace(self.path)
class Renderer:
 def __init__(self,lib,w,h,center,ymag):
  self.dll=ctypes.CDLL(str(lib));self.fn=self.dll.render_mesh
  self.fn.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_float),ctypes.c_int,ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_float,ctypes.c_float,ctypes.POINTER(ctypes.c_ubyte),ctypes.POINTER(ctypes.c_ubyte)]
  self.fn.restype=None;self.w=w;self.h=h;self.center=center;self.ymag=ymag
 def render(self,v,faces):
  v=np.ascontiguousarray(v,dtype=np.float32);f=np.ascontiguousarray(faces,dtype=np.int32)
  normals=np.zeros_like(v);tri=v[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
  for j in range(3):np.add.at(normals,f[:,j],n)
  normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
  rgb=np.empty((self.h,self.w,3),dtype=np.uint8);mask=np.empty((self.h,self.w),dtype=np.uint8)
  self.fn(v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),normals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),len(v),f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),len(f),self.w,self.h,float(self.center[0]),float(self.center[1]),float(self.ymag),rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),mask.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
  if not mask.any():return Image.fromarray(rgb),True
  clipped=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
  return Image.fromarray(rgb),clipped

def primary(metrics,dataset):
 prefs=['PVE_H_Full_mm','pve_h_mm','full_hidden_pve_mm'] if dataset=='bedlam' else ['MVE_mm']
 for k in prefs:
  if any(k in r for r in metrics.get('by_step',{}).values()):return k,'PVE-H (Full)' if dataset=='bedlam' else 'MVE (whole body)'
 return None,'Accuracy unavailable'
def val(metrics,k,key):
 try:
  row=metrics['by_step'][f'{k:02d}']
  alias={'PVE_C_Full_mm':'PVE_Clear_Full_mm'}
  v=row.get(key,row.get(alias.get(key,'')));return float(v) if v is not None and math.isfinite(v) else None
 except (KeyError,TypeError):return None
def message(metrics,k,key,label):
 v=val(metrics,k,key);b=val(metrics,0,key)
 if v is None:return label+': NA','#444444'
 if k==0 or b is None:return f'{label}: {v:.3f} mm','#34495e'
 gain=b-v;return f'{v:.3f} mm | gain {gain:+.3f}',('#08734d' if gain>0 else '#ba3341' if gain<0 else '#444444')
def trace_status(dest,k):
 p=dest/f'k{k:02d}.json';r=read(p)
 return r.get('status','ready'),r.get('fallback_reason')
def graph(metrics,key,w,h,t,n):
 im=Image.new('RGB',(w,h),(244,246,248));d=ImageDraw.Draw(im);text(im,(15,10),'Per-frame error (mm)',17)
 series=[]
 for k in STEPS:
  a=metrics.get('framewise',{}).get(f'{k:02d}',{}).get(key,[])
  if len(a)==n:series.append((k,a))
 if not series:
  text(im,(15,65),'No per-frame GT metric',16);return im
 finite=[float(x) for _,a in series for x in a if x is not None and math.isfinite(x)]
 if not finite:return im
 ymin=max(0,min(finite)*.95);ymax=max(ymin+1,max(finite)*1.05);x0,y0=40,50;x1,y1=w-15,h-70
 d.rectangle((x0,y0,x1,y1),outline='#b7bdc5')
 for y in [ymin,(ymin+ymax)/2,ymax]:
  yp=y1-(y-ymin)/(ymax-ymin)*(y1-y0);text(im,(2,yp-7),f'{y:.0f}',11)
 for k,a in series:
  line=[]
  for i,v in enumerate(a):
   if v is not None and math.isfinite(v):line.append((x0+i/max(1,n-1)*(x1-x0),y1-(v-ymin)/(ymax-ymin)*(y1-y0)))
   elif len(line)>1:d.line(line,fill=COLORS[STEPS.index(k)],width=2);line=[]
  if len(line)>1:d.line(line,fill=COLORS[STEPS.index(k)],width=2)
 xp=x0+t/max(1,n-1)*(x1-x0);d.line((xp,y0,xp,y1),fill='#171c26',width=1)
 for j,k in enumerate(STEPS):text(im,(12+(j%3)*98,h-55+(j//3)*23),'B0' if k==0 else f'K={k}',13,COLORS[j])
 return im

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case-json',required=True);ap.add_argument('--folder',required=True);ap.add_argument('--backbone',choices=['duomo','genmo'],required=True);a=ap.parse_args()
 desc=read(a.case_json);dest=Path(a.folder);receipt=read(dest/'receipt.json');assert receipt['complete']
 inputs=read(dest/'input.json') if (dest/'input.json').exists() else receipt.get('input',{})
 rgbpaths=inputs.get('rgb_paths') or receipt.get('rgb_paths');assert rgbpaths
 files={k:dest/f'k{k:02d}.npz' for k in STEPS};data={}
 for k,p in files.items():
  with np.load(p,allow_pickle=False) as z:data[k]={q:z[q].copy() for q in ['vertices_world','root_world','faces','frame_ids','timestamps','K','T_camera_from_world']}
 base=data[0];n=len(base['frame_ids']);assert n==len(rgbpaths)
 for k,d in data.items():
  for q in ['frame_ids','timestamps','root_world','faces']:assert np.array_equal(d[q],base[q]),(k,q)
  assert np.isfinite(d['vertices_world']).all()
 times=base['timestamps'];dt=np.diff(times);fps=1/float(np.median(dt));assert np.allclose(dt,1/fps,rtol=1e-4,atol=1e-6),'Irregular timing requires VFR export'
 display_ids=base['frame_ids'].copy()
 capture=None;rgb_source=dict(kind='audited_cached_frames',paths=rgbpaths)
 if not all(Path(x).exists() for x in rgbpaths):
  if desc['dataset']!='emdb':raise FileNotFoundError('Missing non-EMDB RGB input')
  from motionttt.paths import rebase_dataset_references
  manifest_path=ROOT.parent/'datasets/MotionTTT/EMDB/prepared/evaluation_v1'/desc['id']/'input_manifest.json'
  manifest_data=rebase_dataset_references(read(manifest_path));video=Path(manifest_data['video'])
  assert sha(video)==manifest_data['video_sha256']
  source_ids=np.asarray(manifest_data['source_frame_ids'])
  if not np.array_equal(source_ids,base['frame_ids']):
   assert np.array_equal(base['frame_ids'],np.arange(n)),'Unknown native/source frame mapping'
   first=int(desc['id'].split('__f')[1].split('_')[0]);assert np.array_equal(source_ids,first+np.arange(n))
  display_ids=source_ids
  capture=cv2.VideoCapture(str(video));assert capture.isOpened()
  rgb_source=dict(kind='streaming_exact_lossless_input_video',video=str(video),sha256=sha(video),manifest_sha=sha(manifest_path),no_duplicate_decoded_frames=True)
 mask=None;mp=inputs.get('deployment_mask_path') or inputs.get('deployment_raster')
 if mp:
  with np.load(mp,allow_pickle=False) as z:mask=np.unpackbits(z['packed'],count=int(np.prod(z['shape']))).reshape(tuple(z['shape'])).astype(bool)
  assert len(mask)==n
 metrics=read(dest/'metrics.json') if (dest/'metrics.json').exists() else {};key,label=primary(metrics,desc['dataset'])
 # A single first-frame camera rotation and baseline-only bounds are used for ALL steps.
 R=base['T_camera_from_world'][0,:3,:3];axis=np.diag([1.,-1.,-1.]);rot=R.T@axis
 centered={k:(d['vertices_world']-d['root_world'][:,None])@rot for k,d in data.items()}
 side=np.array([[0,0,-1],[0,1,0],[1,0,0]],dtype=float)
 allbase=np.concatenate([centered[0].reshape(-1,3),(centered[0]@side).reshape(-1,3)])
 minimum=allbase.min(0);maximum=allbase.max(0);center=(minimum+maximum)/2
 # Portrait view chosen once from frozen geometry, with 15% common margin.
 ymag=max(.8,(maximum[1]-minimum[1])*.58,(maximum[0]-minimum[0])*.58*568/432)
 lib=ROOT/'assets/runs/qualitative_formal_v1/libmotion_demo_raster.so'
 renderer=Renderer(lib,432,568,center,ymag);media=dest/'videos';media.mkdir(exist_ok=True);previews=dest/'previews';previews.mkdir(exist_ok=True)
 bind=dict(prediction_sha={f'{k:02d}':sha(p) for k,p in files.items()},receipt_sha=sha(dest/'receipt.json'),renderer_sha=sha(__file__),raster_sha=sha(lib),metrics_sha=sha(dest/'metrics.json') if metrics else None,
   rgb_source=rgb_source,display_source_frame_ids=display_ids.tolist(),native_frame_ids=base['frame_ids'].tolist(),common_camera_R=R.tolist(),center=center.tolist(),ymag=float(ymag),root_centered=True,smoothing=False,material='same smooth white clay for all steps',fps=fps,frames=n)
 manifest=dest/'video_manifest.json'
 if manifest.exists():
  old=read(manifest)
  if old['binding']==bind and all(sha(dest/x)==h for x,h in old['files'].items()):print('ALREADY_RENDERED',dest,flush=True);return
  raise RuntimeError('Existing rendered binding differs; use a new rendering version')
 prefix=a.backbone.upper()+'__'+desc['name']+'__s11'
 filenames={k:media/(prefix+('__k00_BASELINE' if k==0 else f'__k{k:02d}_TTT')+'__white.mp4') for k in STEPS}
 comparison=media/(prefix+'__COMPARE_k00_k03_k05_k10_k20__white.mp4')
 enc={k:Encoder(p,1296,720,fps,p.with_suffix('.encode.log')) for k,p in filenames.items()};cmp=Encoder(comparison,1920,1032,fps,comparison.with_suffix('.encode.log'))
 clipped={str(k):[] for k in STEPS};selected=sorted(set(int(np.clip(x,0,n-1)) for x in desc.get('display_frames',[0,n//2,n-1])));sheets=[];start=time.time()
 for t in range(n):
  if capture is not None:
   ok,frame=capture.read();assert ok,('Input video decode failed',t)
  else:
   frame=cv2.imread(rgbpaths[t]);assert frame is not None,rgbpaths[t]
  frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
  if mask is not None:frame[mask[t]]=0
  inp=fit(frame,(432,568));fronts={};sides={}
  for k in STEPS:
   fronts[k],cl1=renderer.render(centered[k][t],data[k]['faces']);sides[k],cl2=renderer.render(centered[k][t]@side,data[k]['faces'])
   if cl1 or cl2:clipped[str(k)].append(t)
   page=Image.new('RGB',(1296,720),'#f4f6f8');head=f'{a.backbone.upper()} | '+('Frozen baseline' if k==0 else f'Meta + TTT: {k} updates')
   text(page,(18,10),head,25);text(page,(18,41),f'{desc["name"]} | source frame {int(display_ids[t])} | {t/fps:.2f}s',18)
   page.paste(inp,(0,68));page.paste(fronts[k],(432,68));page.paste(sides[k],(864,68))
   for x,s in [(15,'Actual RGB input'),(447,'White mesh: fixed view'),(879,'White mesh: side view')]:text(page,(x,640),s,18)
   msg,col=message(metrics,k,key,label);text(page,(18,670),msg,22,col)
   status,reason=trace_status(dest,k)
   if status not in ['ready','complete']:text(page,(520,673),'FALLBACK: frozen prediction',19,'#b71c1c')
   elif clipped[str(k)] and clipped[str(k)][-1]==t:text(page,(650,673),'Mesh exceeds baseline view bounds',18,'#b71c1c')
   else:text(page,(710,673),'Root translation retained | no smoothing',17)
   if desc['dataset']=='bedlam':
    clear=val(metrics,k,'PVE_C_Full_mm');allerr=val(metrics,k,'PVE_All_Full_mm')
    if clear is not None and allerr is not None:text(page,(18,698),f'Clip mean: Hidden / Clear / All (full mesh) = {val(metrics,k,key):.3f} / {clear:.3f} / {allerr:.3f} mm',15)
   else:text(page,(18,698),'Clip-mean whole-body error; natural hidden-region GT unavailable',15)
   enc[k].push(page)
  page=Image.new('RGB',(1920,1032),'#f4f6f8');text(page,(15,8),f'{a.backbone.upper()} | {desc["name"]} | frame {int(display_ids[t])} | {t/fps:.2f}s',27)
  text(page,(15,42),'Same input / supports / sampling noise | White mesh: fixed view + side | Footer: CLIP-MEAN errors in mm',19)
  page.paste(fit(frame,(320,424)),(0,72));page.paste(graph(metrics,key,320,424,t,n),(0,496))
  text(page,(12,930),'Input + framewise GT error',17)
  text(page,(12,960),'Green gain = lower error',17,'#08734d')
  for col,k in enumerate(STEPS,1):
   x=col*320;page.paste(fronts[k].resize((320,424),Image.Resampling.LANCZOS),(x,72));page.paste(sides[k].resize((320,424),Image.Resampling.LANCZOS),(x,496))
   text(page,(x+10,80),'BASELINE' if k==0 else f'TTT K={k}',22,COLORS[STEPS.index(k)])
   msg,color=message(metrics,k,key,label)
   if k==0:text(page,(x+8,930),label,16);text(page,(x+8,958),('NA' if val(metrics,k,key) is None else f'{val(metrics,k,key):.3f} mm'),22,color)
   else:
    v=val(metrics,k,key);b=val(metrics,0,key);text(page,(x+8,930),'NA' if v is None else f'{v:.3f} mm',22)
    text(page,(x+8,958),'gain NA' if v is None or b is None else f'gain {b-v:+.3f} mm',20,color)
   status,reason=trace_status(dest,k)
   if status not in ['ready','complete']:text(page,(x+8,992),'FALLBACK',15,'#b71c1c')
   elif t in clipped[str(k)]:text(page,(x+8,992),'OUTSIDE VIEW',15,'#b71c1c')
   if desc['dataset']=='bedlam':
    clear=val(metrics,k,'PVE_C_Full_mm');allerr=val(metrics,k,'PVE_All_Full_mm')
    if clear is not None and allerr is not None:text(page,(x+8,992),f'Clear {clear:.2f} | All {allerr:.2f}',15)
  cmp.push(page)
  if t in selected:
   p=previews/f'comparison_source_f{int(display_ids[t]):06d}.jpg';page.save(p,quality=94);sheets.append(p)
  if t%20==0:print('RENDER_FRAME',t,n,flush=True)
 if capture is not None:capture.release()
 for e in enc.values():e.close()
 cmp.close()
 # One representative contact sheet for actual review; all rows are true decoded frames.
 contact=Image.new('RGB',(1440,round(1032*1440/1920)*len(sheets)),'white')
 for i,p in enumerate(sheets):
  im=Image.open(p);im=im.resize((1440,774),Image.Resampling.LANCZOS);contact.paste(im,(0,i*774))
 contact.save(previews/'contact_sheet.jpg',quality=93)
 outfiles=[*filenames.values(),comparison,*sheets,previews/'contact_sheet.jpg']
 checks={}
 for p in [*filenames.values(),comparison]:
  result=subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,duration,avg_frame_rate','-of','json',str(p)],text=True);probe=json.loads(result)['streams'][0]
  assert int(probe['nb_read_frames'])==n and probe['codec_name']=='h264',probe;checks[str(p.relative_to(dest))]=probe
  subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(p),'-f','null','-'],check=True,stdout=subprocess.DEVNULL)
 write(manifest,dict(complete=True,binding=bind,files={str(p.relative_to(dest)):sha(p) for p in outfiles},video_checks=checks,clipped_frames=clipped,
  steps=STEPS,seed=11,accuracy_metric=key,metric_label=label,scene=desc,decoded_all_frames=True,actual_visual_review_pending=True,seconds=time.time()-start))
 print('RENDER_COMPLETE',dest,flush=True)
if __name__=='__main__':main()
