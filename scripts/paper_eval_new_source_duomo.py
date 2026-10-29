"""Label-free tracked-target DuoMo native cache construction for the locked fresh seven-source panel."""
from pathlib import Path
import argparse,copy,dataclasses,fcntl,hashlib,inspect,json,os,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.setdefault('YOLO_AUTOINSTALL','false')
import cv2,numpy as np,torch
import paper_eval_tracked_bridge as common
import paper_eval_tracked_frontend as tracked
from motionttt.contracts import ObservationBundle,RecoveryTargets,RecoveryTask,Episode,MaskedTask
from motionttt.data.clip_dataset import load_observation_bundle,save_observation_bundle
from motionttt.data.episode_bank import save_episode_bank
from motionttt.data.episodes import InsufficientObservations
from motionttt.observations.raster_occlusion import limb_raster,points_in_raster,save_mask,load_mask,mask_digest
from motionttt.observations.corruption import permitted_context
from motionttt.ttt.support import missing_limb_and_duration
from motionttt.experiments.gem.inference import forbid_labels
OUT=common.OUT/'formal';CANON=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_paper_new_sources_20261029')
read,write,sha,ref=common.read,common.write,common.sha,common.ref
def save(path,x):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial');torch.save(cpu(x),q);q.replace(p)
def cpu(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu()
 if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
 if isinstance(x,list):return [cpu(v) for v in x]
 if isinstance(x,tuple):return tuple(cpu(v) for v in x)
 return x
def job_gate():
 p=read(OUT/'protocol.json');jobs=read(OUT/'jobs.json');assert jobs['protocol']['sha256']==sha(OUT/'protocol.json')
 for path,h in p['source_files'].items():assert sha(ROOT/path)==h,'Bound native source changed'
 assert jobs['expected']==84 and len(jobs['jobs'])==84
 return p,jobs
def decoded(job):
 sel=read(job['RGB_track_selection']['path']);assert sha(job['RGB_track_selection']['path'])==job['RGB_track_selection']['sha256']
 video=job['source']['video'];assert sha(video['path'])==video['sha256']
 cap=cv2.VideoCapture(video['path']);rows=[]
 for _ in range(job['source']['frames']):
  ok,x=cap.read()
  if not ok:raise ValueError('Missing RGB frame')
  rows.append(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))
 cap.release();raw=np.stack(rows)
 assert list(raw.shape)==sel['RGB_shape'] and hashlib.sha256(raw.tobytes()).hexdigest()==sel['RGB_pixel_sha256']
 return raw,sel
class Builder:
 def __init__(self):
  self.plugin=None;self.runtime=None
  p=ROOT/'assets/preparation/formal_v1/frontend/20221010_3-10_500_batch01hand_zoom_suburb_d__seq_000001_rp_ashley_posed_003_1078.json'
  self.template=read(p);self.template.update(person_protocol=tracked.PROTOCOL)
  self.config_ref=ref(p);self.parts=torch.tensor(read(ROOT/'assets/topology/declared_body_parts.json')['vertex_to_part'],dtype=torch.long)
  self.protocol,self.jobs=job_gate()
 def cal(self,job):
  path=CANON/'camera'/(job['source_case']+'.npz')
  with np.load(path,allow_pickle=False) as z:d={k:torch.from_numpy(z[k].copy()) for k in ['K','T_camera_from_world','image_size','timestamps','frame_ids']}
  T=job['source']['frames'];assert d['K'].shape==(T,3,3) and d['T_camera_from_world'].shape==(T,4,4)
  assert torch.equal(d['frame_ids'],torch.arange(T)) and torch.allclose(d['T_camera_from_world'][0].float(),torch.eye(4),atol=1e-5)
  d['K']=d['K'].float();d['T_camera_from_world']=d['T_camera_from_world'].float();d['image_size']=d['image_size'].float()
  d['frame_valid']=torch.ones(T,dtype=torch.bool) # RGB/camera/time valid, NEVER track-observed.
  reg=torch.load(ROOT/'assets/topology/external/reconstruction/lod6_to_joints.pt',map_location='cpu',weights_only=True)
  if reg.is_sparse:reg=reg.to_dense()
  d['joint_regressor']=reg.float();d['root_weights']=reg[12].float()/reg[12].sum()
  return d,path
 def extract(self,job,raw,cal,association,allowed,raster,role,folder):
  c=copy.deepcopy(self.template);rsha=mask_digest(raster);identity_hash=hashlib.sha256(job['RGB_identity'].encode()).hexdigest()[:16]
  c.update(person_id=job['RGB_identity'],temp_root=str(OUT/'native_tmp'/('target_'+identity_hash+'_'+job['name']+'_'+role+'_'+rsha[:16]+'_'+tracked.PROTOCOL)))
  uv,permitted=tracked.checked_association(association,len(raw));assert not np.any(uv[~permitted])
  assert not np.any(permitted&common.lookup(uv,raster))
  pixels=raw.copy();pixels[raster]=0
  assert np.array_equal(pixels[~raster],raw[~raster]) and not pixels[raster].any()
  request=dict(K=cal['K'],image_size=cal['image_size'],frame_ids=cal['frame_ids'],frame_valid=cal['frame_valid'],allowed_mask=allowed.cpu(),seed=job['seed'])
  inspect.signature(tracked.TrackedRGBPlugin.extract).bind(None,torch.from_numpy(pixels),request,association)
  record=dict(role=role,job=job['name'],RGB_shape=list(raw.shape),masked_RGB_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
      raster_sha256=rsha,permitted_uv_sha256=tracked.array_sha(uv),allowed_hint_sha256=tracked.array_sha(permitted),
      calibration_allowed_sha256=tracked.array_sha(allowed.cpu().numpy()),all_RGB_frames_valid=bool(cal['frame_valid'].all()),
      GT_read=False,source_script_sha256=sha(__file__),tracked_source_sha256=sha(tracked.__file__),native_tmp=c['temp_root'])
  # Full actual request schema/hash and all permission assertions run on CPU
  # before constructing models for the first call and before every RGB forward.
  write(folder/(role+'_CPU_request.json'),record)
  if self.plugin is None:
   self.plugin=tracked.TrackedRGBPlugin(c)
   with forbid_labels():self.plugin._load_models()
   common.precision()
  else:self.plugin.config['temp_root']=c['temp_root']
  before=time.monotonic()
  with forbid_labels():e=self.plugin.extract(torch.from_numpy(pixels),request,association)
  common.precision()
  valid=allowed.cpu()&e.reliable_visible.cpu()&~points_in_raster(e.uv.cpu(),raster,margin=2)
  conf=torch.where(valid,e.confidence.cpu(),torch.zeros_like(e.confidence.cpu()))
  clean_uv=torch.where(valid[...,None],e.uv.cpu(),torch.zeros_like(e.uv.cpu()))
  features=e.features.cpu().clone();fp=allowed.cpu().any(-1)&cal['frame_valid']&torch.from_numpy(pixels).flatten(1).any(-1).bool()
  assert fp.dtype==torch.bool
  features[~fp]=0;detected=torch.tensor(self.plugin.selection_passes[0]['detected'],dtype=torch.bool)
  assert not valid[~detected].any() and not conf[~detected].any()
  obs=ObservationBundle(clip_id=job['RGB_identity'],person_id=job['subject'],source_group=job['source_group'],
      uv=clean_uv,confidence=conf,reliable_visible=valid,features=features,feature_allowed=fp,rgb_paths=(),
      **cal,metadata=dict(protocol='rgb_local_occlusion',coordinate_system='first-camera-relative world',timestamps_verified=True,
        camera_source='benchmark_known_camera',natural_visibility_verified=False,reliability_is_diagnostic=True,
        reliability_source=e.reliability_source,person_protocol=tracked.PROTOCOL,pixel_erasure_verified=True,raster_mask_sha256=rsha,
        source_video=job['source']['video'],source_frame_ids=cal['frame_ids'].tolist(),target_identity=job['RGB_identity'],
        RGB_request=ref(folder/(role+'_CPU_request.json')),interpolated_boxes_are_observations=False)).validate()
  op=folder/(role+'_observations.npz');save_observation_bundle(obs,op,overwrite=False)
  receipt=dict(complete=True,role=role,observations=ref(op),request=ref(folder/(role+'_CPU_request.json')),seconds=time.monotonic()-before,
      frame_count=len(raw),frame_valid_count=int(obs.frame_valid.sum()),detected_frames=int(detected.sum()),reliable_count=int(valid.sum()),
      tracking=copy.deepcopy(self.plugin.selection_passes),frontend=self.plugin.fingerprint(),labels_read=False,contains_labels=False)
  rp=folder/(role+'_frontend_receipt.json');write(rp,receipt)
  return obs,ref(op),ref(rp)
 def original(self,job,raw,sel,cal):
  folder=OUT/'original'/job['source_case'];folder.mkdir(parents=True,exist_ok=True);path=folder/'receipt.json'
  binding=dict(protocol=ref(OUT/'protocol.json'),selection=job['RGB_track_selection'],camera=ref(CANON/'camera'/(job['source_case']+'.npz')),source_script=ref(__file__))
  if path.exists():
   r=read(path);assert r['binding']==binding and sha(r['observations']['path'])==r['observations']['sha256']
   return load_observation_bundle(r['observations']['path']),r['observations'],ref(path)
  association=tracked.association_from_selection(job['RGB_track_selection']['path'])
  obs,op,fp=self.extract(job,raw,cal,association,torch.ones(len(raw),595,dtype=torch.bool),np.zeros(raw.shape[:3],bool),'original',folder)
  write(path,dict(complete=True,binding=binding,observations=op,frontend_receipt=fp,labels_read=False,contains_labels=False))
  return obs,op,ref(path)
 def native(self,obs,allowed,seed,key):
  if self.runtime is None:
   from paper_eval_worker import Runtime
   self.runtime=Runtime('duomo')
  a=self.runtime.a;common.precision();context=permitted_context(obs.to('cuda'),allowed.to('cuda'),'rgb_local_occlusion')
  if int((context.allowed&(context.confidence>0)).sum())<4:raise InsufficientObservations('Too few legal actual dense observations for native reconstruction')
  with torch.no_grad(),forbid_labels():proposal=a.provider.reconstruct(context,seed=seed)
  task=MaskedTask(proposal,context,key,'rgb_local_occlusion').validate()
  common.precision()
  with forbid_labels():cache=a.prepare(task,seed)
  error=float((cache['baseline_mesh']-task.proposal.mesh_world()).abs().max())
  if error>=1e-5:raise ValueError('New tracked native proposal/cache mismatch: '+str(error))
  return task,cache,error
 def case(self,job):
  before=time.monotonic();folder=OUT/'duomo_inputs'/job['name'];folder.mkdir(parents=True,exist_ok=True)
  path=folder/'receipt.json';binding=dict(protocol=ref(OUT/'protocol.json'),jobs=ref(OUT/'jobs.json'),job=job,script=ref(__file__),
      wrapper=ref(tracked.__file__),canonical_camera=ref(CANON/'camera'/(job['source_case']+'.npz')))
  with (folder/'lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if path.exists():
    r=read(path);assert r['binding']==binding
    for key in ['bank','cache','deployment_mask','observations']:
     if key in r:assert sha(r[key]['path'])==r[key]['sha256']
    print('VERIFIED_FORMAL_DUOMO',job['name'],r['status'],flush=True);return r
   common_fields=dict(complete=True,id=job['id'],name=job['name'],job=job,binding=binding,labels_read=False,contains_labels=False)
   try:
    raw,sel=decoded(job);cal,cp=self.cal(job);original,original_ref,original_receipt=self.original(job,raw,sel,cal)
    D,_,dinfo=limb_raster(original,original.reliable_visible,self.parts,[job['part_id']],job['duration'],job['seed']+1)
    dp=folder/'deployment.npz';save_mask(dp,D)
    allowed=original.reliable_visible&~points_in_raster(original.uv,D,margin=2)
    association=dict(uv=original.uv.numpy(),allowed=allowed.numpy(),target_identity=job['RGB_identity'],source_kind='rgb_dense_observations',source_receipt=original_receipt,frame_ids=np.arange(len(raw)))
    deployed,obsref,fd=self.extract(job,raw,cal,association,allowed,D,'deployment',folder);O=deployed.reliable_visible
    final,final_cache,error=self.native(deployed,O,job['seed']+3000,hashlib.sha256((job['id']+'final'+fd['sha256']).encode()).hexdigest())
    supports=[];caches={'final':final_cache};support_info=[];fallback=None
    pid,durations,selection=missing_limb_and_duration(deployed,O,self.parts)
    for i,seconds in enumerate(durations):
     try:
      S,M,info=limb_raster(deployed,O,self.parts,[pid],seconds,job['seed']+100+i*997)
      assert not bool((M&points_in_raster(deployed.uv,D)).any())
      ap=O&~M&~points_in_raster(deployed.uv,S,margin=2)
      association=dict(uv=deployed.uv.numpy(),allowed=ap.numpy(),target_identity=job['RGB_identity'],source_kind='rgb_dense_observations',source_receipt=fd,frame_ids=np.arange(len(raw)))
      fresh,fo,fr=self.extract(job,raw,cal,association,ap,D|S,'support'+str(i),folder)
      ap=ap & fresh.reliable_visible
      assert not bool((ap&points_in_raster(deployed.uv,D|S)).any())
      task,cache,err=self.native(fresh,ap,job['seed']+1000+i,hashlib.sha256((job['id']+'support'+str(i)+fr['sha256']).encode()).hexdigest())
      supports.append(RecoveryTask(task,M.to('cuda')));caches['support_'+str(i)]=cache
      sp=folder/f'support_{i}.npz';save_mask(sp,S)
      support_info.append(dict(**info,path=str(sp),sha256=sha(sp),fresh_observations=fo,frontend_receipt=fr,target_mask_sha256=tracked.array_sha(M.numpy()),
         anchor_mask_sha256=tracked.array_sha(ap.numpy()),saved_y_sha256=tracked.array_sha(deployed.uv.numpy()),native_cache_max_error=err))
     except InsufficientObservations as e:fallback=str(e);supports=[];caches={'final':final_cache};break
    ep=Episode(supports,final,final,RecoveryTargets.from_observations(deployed.to('cuda')),~O.to('cuda'),O.to('cuda'),torch.zeros_like(O).to('cuda'),None).validate()
    metadata=dict(contains_labels=False,job=job,selection=selection,deployment=dinfo,support=support_info,fallback_reason=fallback,protocol_sha256=sha(OUT/'protocol.json'))
    bank=folder/'episode.pt';save_episode_bank(bank,ep,metadata);cachepath=folder/'cache.pt';save(cachepath,dict(contains_labels=False,bank_sha256=sha(bank),caches=caches))
    r=dict(**common_fields,status='fallback' if fallback else 'ready',bank=ref(bank),cache=ref(cachepath),deployment_mask=ref(dp),observations=obsref,
       original_observations=original_ref,supports=support_info,metadata=metadata,fallback_reason=fallback,native_cache_max_error=error,
       provider=self.runtime.a.provider.fingerprint(),frame_valid_count=len(raw),target_identity=job['RGB_identity'],seconds=time.monotonic()-before)
   except (InsufficientObservations,tracked.AssociationFailure) as e:
    r=dict(**common_fields,status='input_failure',reason=str(e),seconds=time.monotonic()-before)
    if (folder/'deployment.npz').exists():r['deployment_mask']=ref(folder/'deployment.npz')
    if (folder/'deployment_observations.npz').exists():r['observations']=ref(folder/'deployment_observations.npz')
   write(path,r);print('FORMAL_DUOMO',job['name'],r['status'],round(r['seconds'],2),flush=True);return r
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',default='u001_bedlam_arm');p.add_argument('--all',action='store_true');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--cpu-check',action='store_true');a=p.parse_args()
 torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);common.precision()
 b=Builder();jobs=b.jobs['jobs'] if a.all else [x for x in b.jobs['jobs'] if x['name']==a.case];jobs=jobs[a.rank::a.workers]
 if a.cpu_check:
  for j in jobs:
   raw,sel=decoded(j);cal,cp=b.cal(j);association=tracked.association_from_selection(j['RGB_track_selection']['path'])
   uv,allowed=tracked.checked_association(association,len(raw));assert cal['frame_valid'].all() and len(raw)==len(uv)
   assert not torch.cuda.is_initialized();write(OUT/'CPU_original_requests'/(j['name']+'.json'),dict(complete=True,script=ref(__file__),protocol=ref(OUT/'protocol.json'),
       RGB_shape=list(raw.shape),RGB_pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),camera=ref(cp),selection=j['RGB_track_selection'],
       observed_association_frames=int(allowed.any(1).sum()),RGB_frame_valid_count=int(cal['frame_valid'].sum()),GT_read=False,model_constructor_called=False))
  print('FORMAL_CPU_REQUEST_PASSED',len(jobs));return
 torch.cuda.reset_peak_memory_stats()
 with forbid_labels():
  for j in jobs:b.case(j)
 if b.runtime is not None:b.runtime.frozen_check()
 write(OUT/'duomo_worker_receipts'/('single_'+a.case+'.json' if not a.all else str(a.rank)+'.json'),dict(complete=True,cases=[j['name'] for j in jobs],
      script=ref(__file__),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),labels_read=False))
if __name__=='__main__':main()

