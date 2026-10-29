"""Fresh source-panel GENMO input packets, with labels prohibited throughout.

The original/deployment masks and permitted target association come from the
separate RGB-only DuoMo frontend. GENMO always re-extracts its own masked RGB
conditions and its own recovery targets. No stored model prediction is reused.
"""
import argparse,fcntl,hashlib,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import av
import numpy as np
import torch
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask,save_mask,mask_digest
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.backbones.gem.conditioning import joint_hits,support_raster
from motionttt.experiments.gem.preparation import make_data,select_part
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.experiments.gem import runtime as rt
from motionttt.ttt.episodic import AdaptationFailure,restrict_recovery_observations
from paper_eval_tracked_frontend import AssociationFailure,array_sha
from paper_eval_tracked_gem_frontend import TrackedGEMFrontend
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1/data/new_source_repair/formal'
read=lambda p:json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=rt.sha(p))
def require_ref(record):
 if set(record)!={'path','sha256'} or rt.sha(record['path'])!=record['sha256']:raise ValueError('Input reference changed')
 return Path(record['path'])
def bound():
 jobs=read(OUT/'jobs.json');protocol=read(OUT/'protocol.json')
 assert jobs['complete'] and jobs['expected']==84 and len(jobs['jobs'])==84 and jobs['protocol']==ref(OUT/'protocol.json')
 for relative,h in protocol['source_files'].items():assert rt.sha(ROOT/relative)==h,relative
 assert protocol['N']==2 and protocol['K']==3 and protocol['sampling_steps']==50
 return jobs,protocol

def decode_rgb(video,n):
 frames=[];times=[]
 with av.open(str(video)) as container:
  for frame in container.decode(video=0):
   if frame.pts is None or frame.time_base is None:raise ValueError('Actual RGB PTS required')
   frames.append(frame.to_ndarray(format='rgb24'));times.append(float(frame.pts*frame.time_base))
   if len(frames)==n:break
 if len(frames)!=n:raise ValueError('Missing decoded RGB time tokens')
 return np.stack(frames),np.asarray(times,np.float64)

def request(job):
 # No labels/Full labels/GT materialization manifest is opened here.
 _,protocol=bound();duo_path=OUT/'duomo_inputs'/job['name']/'receipt.json'
 if not duo_path.exists():raise FileNotFoundError('Awaiting current formal DuoMo deployment receipt: '+str(duo_path))
 duo=read(duo_path)
 if duo.get('status')=='input_failure':raise AdaptationFailure('Shared deployment has no legal RGB target association: '+str(duo.get('reason')))
 obs_path=require_ref(duo['observations']);mask_path=require_ref(duo['deployment_mask']);obs=load_observation_bundle(obs_path);D=load_mask(mask_path)
 n=min(120,int(job['source']['frames']));assert len(obs.frame_ids)==n and torch.equal(obs.frame_ids.cpu(),torch.arange(n))
 if not bool(obs.frame_valid.all()):raise ValueError('RGB/camera frame validity must retain every actual source time, independently of tracking')
 assert D.shape[0]==n and tuple(D.shape[1:])==(int(obs.image_size[0,1]),int(obs.image_size[0,0]))
 video=require_ref(job['source']['video']);rgb,times=decode_rgb(video,n)
 if rgb.shape[:3]!=D.shape or not np.allclose(times,obs.timestamps.numpy(),atol=1e-4,rtol=0):raise ValueError('RGB/mask/observation clock or shape differs')
 O=obs.reliable_visible.numpy();uv=obs.uv.numpy();hidden=joint_hits(uv,D,margin=0)
 if np.any(O&hidden):raise ValueError('Deployment-hidden dense coordinates were admitted as target association')
 permitted=O&~hidden;uv=np.where(permitted[...,None],uv,0).astype(np.float32)
 association=dict(uv=uv,allowed=permitted,target_identity=job['RGB_identity'],source_kind='rgb_dense_observations',source_receipt=ref(obs_path))
 deployed=rgb.copy();deployed[D]=0
 binding=dict(builder=ref(__file__),jobs=ref(OUT/'jobs.json'),protocol=ref(OUT/'protocol.json'),duomo_deployment_receipt=ref(duo_path),observations=ref(obs_path),deployment_mask=ref(mask_path),
  source_video=job['source']['video'],native_gem_config=rt.config(),legal_dense_association_uv_sha256=array_sha(uv),legal_dense_allowed_sha256=array_sha(permitted),
  target_identity=job['RGB_identity'],labels_allowed=False)
 return obs,rgb,deployed,D,association,binding

def role_time_contract(role,observations):
 n=len(observations.frame_ids);batch=role['batch'];length=torch.as_tensor(batch['length']).cpu().reshape(-1)
 if length.numel()!=1 or int(length[0])!=n:raise ValueError('Native GEM motion length dropped actual RGB time tokens')
 padded=int(batch['L'])
 if padded<n:raise ValueError('Native GEM packet is shorter than the RGB timeline')
 if role['root_camera'].shape[0]!=n or role['K'].shape[0]!=n or role['T_camera_from_world'].shape[0]!=n:raise ValueError('Native root/camera packet lost source frames')
 if not observations.frame_valid.all():raise ValueError('Frame validity may not be replaced by track observations')
 return dict(actual_RGB_time_tokens=n,frame_valid_count=int(observations.frame_valid.sum()),native_valid_length=int(length[0]),native_padded_length=padded,padding_slots=padded-n,
  tracking_observation_count_is_not_temporal_length=True)

def dry_run(job):
 with forbid_labels():
  try:
   obs,rgb,deployed,D,association,binding=request(job)
   rec=dict(complete=True,CPU_only=True,model_loaded=False,labels_read=False,job=job['name'],frames=len(rgb),RGB_shape=list(rgb.shape),frame_valid_count=int(obs.frame_valid.sum()),
    original_time_tokens_retained=True,tracking_does_not_set_frame_valid=True,mask_sha256=mask_digest(D),actual_deployment_black_pixels=bool(np.all(deployed[D]==0)),binding=binding)
  except FileNotFoundError as exc:
   n=min(120,int(job['source']['frames']));rgb,times=decode_rgb(require_ref(job['source']['video']),n)
   with np.load(require_ref(job['source']['camera']),allow_pickle=False) as camera:
    if not np.allclose(times,camera['timestamps'][:n],atol=1e-4,rtol=0):raise ValueError('Source RGB clock differs from independent calibration')
   rec=dict(complete=False,CPU_only=True,model_loaded=False,labels_read=False,job=job['name'],actual_source_frames=len(rgb),RGB_shape=list(rgb.shape),source_camera_clock_verified=True,expected_frames=n,status='awaiting_Duo_deployment',reason=str(exc))
 rt.write(OUT/'genmo_inputs'/job['name']/'dry_run.json',rec);return rec

class Builder:
 def __init__(self):
  rt.precision();self.adapter=GEMAdapter(rt.config());self.frontend=TrackedGEMFrontend(rt.config()['upstream_root'],ROOT/'assets',OUT/'tmp/genmo_rgb_tracking')
  self.frozen=[(p,p._version) for p in self.adapter.model.parameters()]
  self.frontend_fingerprint=self.frontend.configuration_fingerprint()
 def unchanged(self):
  if any(p.requires_grad or p._version!=version or p.grad is not None for p,version in self.frozen):raise RuntimeError('Frozen GEM backbone changed')
 def prepare(self,job):
  folder=OUT/'genmo_inputs'/job['name'];folder.mkdir(parents=True,exist_ok=True)
  with (folder/'lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   with forbid_labels():return self._prepare_locked(job,folder)
 def _prepare_locked(self,job,folder):
  begin=time.monotonic();receipt_path=folder/'receipt.json'
  try:obs,rgb,deployed,D,association,binding=request(job)
  except AdaptationFailure as exc:
   failed_binding=dict(builder=ref(__file__),jobs=ref(OUT/'jobs.json'),protocol=ref(OUT/'protocol.json'),duomo_deployment_receipt=ref(OUT/'duomo_inputs'/job['name']/'receipt.json'),labels_allowed=False)
   rec=dict(id=job['id'],name=job['name'],job=job,status='input_failure',reason=str(exc),labels_read=False,preparation_binding=failed_binding,upstream_input_failure=True)
   if receipt_path.exists() and read(receipt_path)!=rec:raise ValueError('Upstream failed-input binding changed')
   rt.write(receipt_path,rec);return rec
  binding.update(frontend=self.frontend_fingerprint,
   shared_tracked_source=ref(ROOT/'scripts/paper_eval_tracked_frontend.py'),GEM_tracked_source=ref(ROOT/'scripts/paper_eval_tracked_gem_frontend.py'))
  if receipt_path.exists():
   old=read(receipt_path)
   if old['preparation_binding']!=binding:raise ValueError('New source GEM input binding mismatch; explicit migration required')
   if old.get('episode'):assert rt.sha(old['episode'])==old['episode_sha256']
   return old
  try:
   original=self.frontend.extract(deployed,association);data,O=make_data(original,obs,D)
   uv=original['kp2d'][...,:2].numpy();size=obs.image_size.numpy()[:,None]
   O &= np.isfinite(uv).all(-1)&(uv>=0).all(-1)&(uv<size).all(-1)
   cal=dict(K=obs.K.cpu(),T_camera_from_world=obs.T_camera_from_world.cpu());seed=int(job['seed']);assert 0<=seed<2**31-4000
   final=self.adapter.prepare_role(data,cal,seed+3000);time_contract=role_time_contract(final,obs);part,duration,fps=select_part(O,obs.timestamps.numpy())
   original_receipt=folder/'deployment_tracking.json';rt.write(original_receipt,dict(original['tracking_receipt'],native_target_uv_sha256=array_sha(np.where(O[...,None],uv,0)),native_target_allowed_sha256=array_sha(O),native_observation_kind='fresh masked-RGB COCO17'))
   supports=[];support_info=[];fallback=None
   for i in range(2):
    try:
     S,M,info=support_raster(original['kp2d'].numpy(),O,dict(bbx_xys=original['bbx_xys'],image_shape=rgb.shape[1:3]),duration,fps,seed+1000+i*997,part)
     combined=D|S;pixels=rgb.copy();pixels[combined]=0;permitted=O&~joint_hits(uv,S)
     if np.any(M&~O):raise ValueError('Support target is not a deployment-visible observation')
     legal_uv=np.where(permitted[...,None],uv,0).astype(np.float32)
     assoc=dict(uv=legal_uv,allowed=permitted,target_identity=job['RGB_identity'],source_kind='rgb_dense_observations',source_receipt=ref(original_receipt))
     fresh=self.frontend.extract(pixels,assoc);fresh_data,visible=make_data(fresh,obs,combined);anchors=O&visible&~joint_hits(uv,S)
     if (M.any(1)&~anchors.any(1)).any():raise AdaptationFailure('Fresh support lost every legal anchor in a recovery-target frame')
     role=self.adapter.prepare_role(fresh_data,cal,seed+1000+i);support_time_contract=role_time_contract(role,obs);mask_path=folder/f'support_{i}.npz';save_mask(mask_path,S)
     track_path=folder/f'support_{i}_tracking.json';rt.write(track_path,fresh['tracking_receipt'])
     supports.append(dict(role=role,target_mask=torch.from_numpy(M),anchors=torch.from_numpy(anchors)))
     support_info.append(dict(**info,pixel_sha256=fresh['pixel_sha256'],mask=ref(mask_path),mask_sha256=rt.sha(mask_path),tracking=ref(track_path),
      actual_rgb_remasked=True,conditions_reextracted=True,frame_valid_count=int(obs.frame_valid.sum()),actual_time_tokens=len(obs.frame_ids),
      detection_missed_frames=fresh['detection_missed_frames'],native_time_contract=support_time_contract))
    except (AdaptationFailure,AssociationFailure) as exc:fallback=str(exc);supports=[];support_info=[];break
   targets=original['kp2d'][...,:2].clone();confidence=original['kp2d'][...,2].clone();targets[~torch.from_numpy(O)]=0;confidence[~torch.from_numpy(O)]=0
   episode=dict(contains_labels=False,final=final,supports=supports,target_uv=targets,target_confidence=confidence,reliable_visible=torch.from_numpy(O),
    image_size=obs.image_size.cpu(),frame_ids=obs.frame_ids.cpu(),timestamps=obs.timestamps.cpu(),frame_valid=obs.frame_valid.cpu(),fallback_reason=fallback)
   episode=restrict_recovery_observations(episode);assert torch.equal(episode['frame_ids'],torch.arange(len(rgb))) and episode['frame_valid'].all()
   path=folder/'episode.pt';tmp=path.with_suffix('.partial');torch.save(episode,tmp);tmp.replace(path);self.unchanged()
   rec=dict(id=job['id'],name=job['name'],job=job,status='fallback' if fallback else 'ready',episode=str(path),episode_sha256=rt.sha(path),contains_labels=False,labels_read=False,
    observations=ref(binding['observations']['path']),deployment_mask=ref(binding['deployment_mask']['path']),deployment_tracking=ref(original_receipt),
    pixel_sha256=original['pixel_sha256'],support=support_info,fallback_reason=fallback,seconds=time.monotonic()-begin,preparation_binding=binding,
    frame_ids=obs.frame_ids.tolist(),actual_time_tokens=len(rgb),frame_valid_count=int(obs.frame_valid.sum()),detection_missed_frames=original['detection_missed_frames'],
    tracking_does_not_set_frame_valid=True,frozen_backbone_unchanged=True,native_time_contract=time_contract)
  except (AdaptationFailure,AssociationFailure,FileNotFoundError) as exc:
   self.unchanged();rec=dict(id=job['id'],name=job['name'],job=job,status='input_failure',reason=str(exc),error_type=type(exc).__name__,labels_read=False,
    seconds=time.monotonic()-begin,preparation_binding=binding,actual_time_tokens=len(rgb),frame_valid_count=int(obs.frame_valid.sum()),tracking_does_not_set_frame_valid=True)
  rt.write(receipt_path,rec);return rec
 def close(self):self.unchanged();self.adapter.close()

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['dry-run','prepare']);parser.add_argument('--job');parser.add_argument('--limit',type=int);parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
 jobs,_=bound();selected=jobs['jobs']
 if args.job:selected=[j for j in selected if j['name']==args.job]
 if args.limit is not None:selected=selected[:args.limit]
 selected=selected[args.rank::args.workers];assert selected
 if args.action=='dry-run':
  for job in selected:print(json.dumps(dry_run(job),sort_keys=True),flush=True)
 else:
  with forbid_labels():
   builder=Builder()
   try:
    for job in selected:
     result=builder.prepare(job);print('GENMO_PREPARED',job['name'],result['status'],flush=True)
   finally:builder.close()
if __name__=='__main__':main()
