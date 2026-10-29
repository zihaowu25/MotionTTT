"""GT-free tracked-target RGB bridge smoke, separate from formal panel generation."""
from pathlib import Path
import argparse,copy,hashlib,json,os,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1';OUT=RUN/'data/new_source_repair'
os.environ.setdefault('YOLO_CONFIG_DIR',str(OUT/'ultralytics_gpu'));os.environ['YOLO_AUTOINSTALL']='false'
import cv2,numpy as np,torch
from motionttt.paths import rebase_dataset_references
import paper_eval_tracked_frontend as tracked
from motionttt.experiments.gem.inference import forbid_labels
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return rebase_dataset_references(json.loads(Path(p).read_text()))
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial')
 q.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def precision():
 torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def lookup(uv,raster):
 u=np.asarray(uv);t,h,w=raster.shape;xy=np.floor(np.nan_to_num(u,nan=-1e6,posinf=-1e6,neginf=-1e6)).astype(np.int64)
 valid=np.isfinite(u).all(-1)&(xy[...,0]>=0)&(xy[...,0]<w)&(xy[...,1]>=0)&(xy[...,1]<h)
 out=np.zeros(u.shape[:2],bool);tt,pp=np.where(valid);out[tt,pp]=raster[tt,xy[tt,pp,1],xy[tt,pp,0]];return out
def raster_box(boxes,observed,shape,start,stop):
 mask=np.zeros(shape,bool);t,h,w=shape
 for i in range(start,min(stop,t)):
  if not observed[i]:continue
  x0,y0,x1,y1=boxes[i];y0+=.5*(y1-y0);x0,y0,x1,y1=np.rint([x0-3,y0-3,x1+3,y1+3]).astype(int)
  mask[i,max(y0,0):min(y1,h),max(x0,0):min(x1,w)]=True
 return mask
def probe(case):
 start=time.monotonic();folder=OUT/'tracked_bridge'/case/'duomo';folder.mkdir(parents=True,exist_ok=True)
 sp=OUT/'rgb_tracking'/case/'selected_rgb_track.json';sel=read(sp);pp=OUT/'qualification_plan.json';plan=read(pp)
 source=plan['rows'][int(case[1:])]['candidate']['source'];assoc0=tracked.association_from_selection(sp)
 assert sel['RGB_video']['sha256']==source['video_sha256']
 T=len(sel['frame_ids']);cap=cv2.VideoCapture(source['video']);frames=[]
 for t in range(T):
  ok,f=cap.read()
  if not ok:raise ValueError('Missing RGB source frame')
  frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 cap.release();pixels=np.stack(frames);assert hashlib.sha256(pixels.tobytes()).hexdigest()==sel['RGB_pixel_sha256'] and list(pixels.shape)==sel['RGB_shape']
 with np.load(source['camera'],allow_pickle=False) as z:K=torch.from_numpy(z['K'][:T].copy()).float();sizes=torch.from_numpy(z['image_size'][:T].copy()).float()
 cp=ROOT/'assets/preparation/formal_v1/frontend/20221010_3-10_500_batch01hand_zoom_suburb_d__seq_000001_rp_ashley_posed_003_1078.json'
 config=read(cp);config.update(person_protocol=tracked.PROTOCOL,person_id=sel['target_identity'],camera_file=source['camera'])
 boxes=np.asarray(sel['boxes_xyxy'],np.float32);observed=np.asarray(sel['observed'],bool)
 policy=dict(kind='Temporary RGB-box lower-half interface smoke, NOT a formal experiment',
     D_frames=[T//3,T//3+30],S_frames=[[8,23],[T-33,T-3]],box_fraction=[0,.5,1,1],padding_px=3,
     mask_source='RGB detection boxes only, no GT UV/boxes',TTT_or_metric_selection=False)
 masks={'original':np.zeros(pixels.shape[:3],bool),'deployment':raster_box(boxes,observed,pixels.shape[:3],*policy['D_frames'])}
 for i,span in enumerate(policy['S_frames']):masks['support'+str(i)]=masks['deployment']|raster_box(boxes,observed,pixels.shape[:3],*span)
 binding=dict(script=ref(__file__),tracked_frontend=ref(tracked.__file__),selection=ref(sp),qualification_plan=ref(pp),
    original_RGB=sel['RGB_video'],camera=ref(source['camera']),base_frozen_frontend_config=ref(cp),mask_policy=policy)
 task=folder/'preparation.json'
 if task.exists():
  old=read(task)
  if old['binding']!=binding:raise ValueError('Bridge source/config changed; explicit migration needed')
  if old.get('complete'):print('ALREADY_COMPLETE',case,flush=True);return
 write(task,dict(complete=False,stage='loading',binding=binding,labels_loaded=False))
 precision();torch.manual_seed(11);torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats()
 plugin=None;results={};receipts=[]
 for role in ['original','deployment','support0','support1']:
  raster=masks[role];rsha=tracked.array_sha(raster)
  key=hashlib.sha256((sel['target_identity']+'|'+role+'|'+rsha+'|'+tracked.PROTOCOL).encode()).hexdigest()[:24]
  config['temp_root']=str(folder/'native_tmp'/('target7_'+role+'_'+rsha[:16]+'_'+tracked.PROTOCOL))
  if plugin is None:
   plugin=tracked.TrackedRGBPlugin(config)
   with forbid_labels():plugin._load_models()
   precision()
  else:plugin.config['temp_root']=config['temp_root']
  if role=='original':association=copy.deepcopy(assoc0);allowed=np.ones((T,595),bool);targets=np.zeros_like(allowed)
  else:
   source_role='original' if role=='deployment' else 'deployment';e=results[source_role]
   extra=raster if role=='deployment' else raster&~masks['deployment']
   hidden=e['reliable_visible'].numpy()&lookup(e['uv'].numpy(),extra)
   allowed=e['reliable_visible'].numpy()&~hidden;targets=np.zeros_like(hidden) if role=='deployment' else hidden
   ridx=0 if source_role=='original' else 1
   association=dict(uv=e['uv'].numpy(),allowed=allowed.copy(),target_identity=sel['target_identity'],source_kind='rgb_dense_observations',
        source_receipt=receipts[ridx]['evidence_receipt'],frame_ids=np.arange(T))
  if role.startswith('support'):
   y=results['deployment']['uv'].numpy();O=results['deployment']['reliable_visible'].numpy()
   assert not np.any(O&lookup(y,masks['deployment']))
   assert not np.any(targets&lookup(y,masks['deployment']))
   assert np.array_equal(targets,O&lookup(y,raster&~masks['deployment']))
   assert not np.any(allowed&lookup(y,raster))
  current=pixels.copy();current[raster]=0
  assert not np.any(current[raster]) and np.array_equal(current[~raster],pixels[~raster])
  uv,am=tracked.checked_association(association,T);assert not np.any(uv[~am])
  calibration=dict(K=K,image_size=sizes,frame_ids=torch.arange(T),frame_valid=torch.ones(T,dtype=torch.bool),
       allowed_mask=torch.from_numpy(allowed),seed=11)
  rp=folder/(role+'_receipt.json');ep=folder/(role+'_evidence.pt');mp=folder/(role+'_raster.npz')
  rb=dict(binding=binding,role=role,cache_key=key,masked_RGB_sha256=tracked.array_sha(current),raster_sha256=rsha,
       permitted_uv_sha256=tracked.array_sha(uv),allowed_sha256=tracked.array_sha(am),native_tmp=config['temp_root'],
       targets_sha256=tracked.array_sha(targets),anchors_sha256=tracked.array_sha(allowed),
       saved_y_source='Fresh V_D extraction' if role.startswith('support') else 'No recovery target in this role',
       saved_y_sha256=tracked.array_sha(results['deployment']['uv'].numpy()) if role.startswith('support') else None,
       target_D_intersection_count=0 if role.startswith('support') else None,
       anchor_D_union_S_intersection_count=0 if role.startswith('support') else None)
  if rp.exists():
   saved=read(rp)
   if saved['role_binding']!=rb or sha(ep)!=saved['evidence']['sha256']:raise ValueError('Role binding differs')
   results[role]=torch.load(ep,map_location='cpu',weights_only=True);receipts.append(dict(**saved,evidence_receipt=ref(rp)))
   print('RESTORED_ROLE',role,flush=True);continue
  print('EXTRACT_ROLE',case,role,'allowed',int(allowed.sum()),'targets',int(targets.sum()),flush=True);rs=time.monotonic()
  with forbid_labels():ev=plugin.extract(torch.from_numpy(current),calibration,association)
  precision();reliable=ev.reliable_visible.clone()&~torch.from_numpy(lookup(ev.uv.numpy(),raster))
  arrays=dict(uv=ev.uv.cpu(),confidence=ev.confidence.cpu(),features=ev.features.cpu(),reliable_visible=reliable,
       allowed=torch.from_numpy(allowed),target_mask=torch.from_numpy(targets),anchors=torch.from_numpy(allowed),
       frame_ids=torch.arange(T),K=K,image_size=sizes,contains_labels=False,reliability_source=ev.reliability_source)
  assert torch.isfinite(arrays['uv']).all() and torch.isfinite(arrays['features']).all()
  assert not torch.any(arrays['target_mask']&arrays['anchors']) and torch.all(reliable<=arrays['allowed'])
  tmp=ep.with_suffix('.pt.partial');torch.save(arrays,tmp);tmp.replace(ep);np.savez_compressed(mp,raster=raster)
  rec=dict(complete=True,role=role,role_binding=rb,evidence=ref(ep),raster=ref(mp),seconds=time.monotonic()-rs,
      reliable_count=int(reliable.sum()),reliable_frames=int(reliable.any(-1).sum()),new_target_count=int(targets.sum()),
      anchors_count=int(allowed.sum()),fresh_masked_RGB_extraction=True,labels_loaded=False,GT_UV_loaded=False,
      GT_boxes_loaded=False,box_hints_are_recovery_targets=False,selection_passes=copy.deepcopy(plugin.selection_passes),
      frozen_frontend_provenance=plugin.fingerprint())
  write(rp,rec);receipts.append(dict(**rec,evidence_receipt=ref(rp)));results[role]=arrays
  write(task,dict(complete=False,stage=role,binding=binding,roles=[ref(folder/(r['role']+'_receipt.json')) for r in receipts],labels_loaded=False))
  print('EXTRACTED_ROLE',role,int(reliable.sum()),round(rec['seconds'],2),flush=True)
 accepted=all(r['reliable_count']>0 for r in receipts) and all(r['new_target_count']>=32 for r in receipts[2:])
 write(task,dict(complete=True,input_bridge_accepted=accepted,binding=binding,roles=[ref(folder/(r['role']+'_receipt.json')) for r in receipts],
    seconds=time.monotonic()-start,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),labels_loaded=False,
    labels_forbidden_during_every_model_forward=True,GT_UV_loaded=False,GT_boxes_loaded=False,
    native_generator_parity_verified=False,TTT_predictions_generated=False,
    frozen_parameters_require_grad_any=any(p.requires_grad for k in ['pose','image'] for p in plugin.models[k].parameters()),
    no_TTT_or_3D_metric_selection=True,temporary_probe_only=True,formal_panel_not_changed=True))
 print('BRIDGE_FINISHED',case,accepted,round(time.monotonic()-start,2),flush=True)
def export(case):
 from PIL import Image,ImageDraw
 from render_motion_demo import fit,font
 folder=OUT/'tracked_bridge'/case/'duomo';sel=read(OUT/'rgb_tracking'/case/'selected_rgb_track.json')
 cap=cv2.VideoCapture(sel['RGB_video']['path']);T=len(sel['frame_ids']);times=[15,T//3+15,T-18];raw=[]
 for t in times:
  cap.set(cv2.CAP_PROP_POS_FRAMES,t);ok,f=cap.read();assert ok;raw.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 cap.release();sheet=Image.new('RGB',(1920,1280),'white');draw=ImageDraw.Draw(sheet)
 draw.text((10,8),'ACTUAL RGB-TRACKED TARGET INPUT BRIDGE; NO GT OBSERVATION',font=font(22),fill='black')
 draw.text((10,42),sel['target_identity'],font=font(15),fill='black')
 for j,role in enumerate(['original','deployment','support0','support1']):
  rp=folder/(role+'_receipt.json')
  if not rp.exists():continue
  r=read(rp);e=torch.load(r['evidence']['path'],map_location='cpu',weights_only=True)
  with np.load(r['raster']['path']) as z:mask=z['raster']
  for k,t in enumerate(times):
   im=raw[k].copy();im[mask[t]]=0;bbox=np.rint(r['selection_passes'][0]['selected_boxes'][t]).astype(int)
   cv2.rectangle(im,tuple(bbox[:2]),tuple(bbox[2:]),(255,170,0),2)
   for pt in e['uv'][t,e['reliable_visible'][t]].numpy():cv2.circle(im,tuple(np.rint(pt).astype(int)),1,(0,255,0),-1)
   b=np.asarray(sel['boxes_xyxy'][t]);lo=np.floor(b[:2]-[50,30]).astype(int);hi=np.ceil(b[2:]+[50,30]).astype(int)
   x0,y0=np.maximum(lo,0);x1,y1=np.minimum(hi,[im.shape[1],im.shape[0]]);tile=fit(im[y0:y1,x0:x1],(640,264),bg=(245,245,245))
   x=k*640;y=80+j*300;draw.text((x+8,y+2),f'{role} f{t} | reliable {int(e["reliable_visible"][t].sum())}',font=font(17),fill='black');sheet.paste(tile,(x,y+30))
 path=folder/'tracked_actual_inputs_three_times.jpg';sheet.save(path,quality=97)
 write(folder/'image_export.json',dict(complete=True,sheet=ref(path),preparation=ref(folder/'preparation.json'),
   actual_image_inspection=False,approved=False,frames=times,GT_boxes_used_for_crop=False));print(path)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare-duomo','export']);p.add_argument('--case',default='c000');a=p.parse_args()
 if a.stage=='export':export(a.case)
 else:
  try:probe(a.case)
  except BaseException as err:
   write(OUT/'tracked_bridge'/a.case/'duomo/failure.json',dict(complete=True,success=False,exception=type(err).__name__,message=str(err),
       traceback=traceback.format_exc(),source=ref(__file__),labels_loaded=False,TTT_predictions_generated=False));raise

