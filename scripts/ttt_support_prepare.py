"""Extend audited per-video support banks with actual RGB remasking; no labels.

Original final input and supports0/1 are retained tensor-for-tensor. A single
maximal bank serves nested prefixes N=1/2/4/8, without selecting by performance.
"""
import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import cv2
import numpy as np
import torch
from motionttt.paths import rebase_dataset_references
from motionttt.observations.raster_occlusion import load_mask,save_mask,mask_digest

DEFAULT_RUN=ROOT/'assets/runs/ttt_support_count_v1'
PANEL_RUN=ROOT/'assets/runs/ttt_horizon_v1'


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()


def read(path):return rebase_dataset_references(json.loads(Path(path).read_text()))
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial')
 q.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def save(path,value):
 p=Path(path);q=p.with_name(p.name+'.partial');torch.save(value,q);q.replace(p)
def cpu_tree(value):
 if isinstance(value,torch.Tensor):return value.detach().cpu()
 if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
 if isinstance(value,list):return [cpu_tree(v) for v in value]
 if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
 return value


def object_sha(value):
 h=hashlib.sha256()
 def visit(x):
  if isinstance(x,torch.Tensor):
   t=x.detach().cpu().contiguous();h.update(str((str(t.dtype),tuple(t.shape))).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
  elif isinstance(x,dict):
   for k in sorted(x):h.update(str(k).encode());visit(x[k])
  elif isinstance(x,(tuple,list)):
   h.update(str(len(x)).encode())
   for y in x:visit(y)
  else:h.update(str(x).encode())
 visit(value);return h.hexdigest()


def native_durations(records,backbone):
 """Use recorded native duration only; missing fields are a hard error."""
 if len(records)!=2:raise ValueError('Expected exactly two historical native supports')
 result=[]
 for index,record in enumerate(records):
  field='requested_seconds' if backbone=='duomo' else 'seconds'
  if field not in record:raise ValueError(f'{backbone} original support{index} has no recorded {field}')
  duration=float(record[field])
  if not np.isfinite(duration) or duration<=0:raise ValueError(f'Invalid recorded {field}: {duration}')
  result.append(duration)
 return result


def compatible_source_migration(run,backbone,case,old,binding):
 """Accept a separately audited source-only preflight migration, never rebind tensors."""
 path=run/'preflight/source_migrations'/f'{backbone}_{case}.json'
 if not path.exists():return False
 m=read(path);before=old['binding'];a=dict(before);b=dict(binding)
 a.pop('source_sha256');b.pop('source_sha256')
 if a!=b or m.get('old_source_sha256')!=before['source_sha256'] or m.get('new_source_sha256')!=binding['source_sha256']:return False
 if m.get('case')!=case or m.get('backbone')!=backbone or not m.get('numerical_selection_unchanged'):return False
 for ref in ('old_source','new_source','diff','original_receipt'):
  item=m[ref]
  if sha(item['path'])!=item['sha256']:raise ValueError('Source migration evidence changed: '+ref)
 if m.get('current_receipt_sha256',m['original_receipt']['sha256'])!=sha(run/'prepared'/backbone/case/'receipt.json'):return False
 return True


def input_rgb(case,obs):
 paths=case['bindings'].get('rgb_paths') or [str(p) for p in obs.rgb_paths]
 frames=[]
 for path in paths:
  image=cv2.imread(str(path))
  if image is None:raise FileNotFoundError(path)
  frames.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
 return np.stack(frames),paths


def original_masks(case,backbone,folder):
 result=[]
 for i,record in enumerate(case['bindings'][backbone]['supports']):
  candidate=record.get('path') or record.get('mask_path')
  if candidate is None:
   base=Path(case['bindings'][backbone].get('episode',case['bindings'][backbone].get('bank'))['path']).parent
   candidate=str(base/f'support_{i}.npz')
  candidate=Path(candidate)
  expected=record.get('sha256') or record.get('mask_sha256')
  if expected and sha(candidate)!=expected:raise ValueError('Original support mask changed')
  target=folder/f'support_{i}.npz'
  if not target.exists():os.link(candidate,target)
  assert sha(candidate)==sha(target)
  result.append(load_mask(candidate))
 return result


def target_stats(index,S,M,anchors,previous_masks,previous_targets,raw,D,record):
 m=M.detach().cpu().numpy() if isinstance(M,torch.Tensor) else np.asarray(M)
 a=anchors.detach().cpu().numpy() if isinstance(anchors,torch.Tensor) else np.asarray(anchors)
 rgb=raw.copy();rgb[D|S]=0
 overlaps=[]
 for j,(other,other_m) in enumerate(zip(previous_masks,previous_targets)):
  overlaps.append(dict(other=j,mask_intersection=int((S&other).sum()),mask_union=int((S|other).sum()),
                       mask_iou=float((S&other).sum()/max(1,(S|other).sum())),
                       target_intersection=int((m&other_m).sum()),target_union=int((m|other_m).sum()),
                       target_iou=float((m&other_m).sum()/max(1,(m|other_m).sum()))))
 union=m.copy()
 for x in previous_targets:union|=x
 return dict(index=index,target_count=int(m.sum()),target_frames=int(m.any(1).sum()),
             anchor_count=int(a.sum()),minimum_target_frame_anchors=int(a[m.any(1)].sum(1).min()) if m.any() else 0,
             target_count_per_frame=m.sum(1).tolist(),anchor_count_per_frame=a.sum(1).tolist(),
             cumulative_target_union_count=int(union.sum()),mask_digest=mask_digest(S),
             combined_mask_digest=mask_digest(D|S),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
             pairwise_overlap=overlaps,policy=record)


def frame_identity(case,obs):
 source=(read(case['bindings']['input_manifest']['path'])['source_frame_ids']
         if case['dataset']=='emdb' else obs.frame_ids.tolist())
 return dict(native_frame_ids=obs.frame_ids.tolist(),source_frame_ids=source,timestamps=obs.timestamps.tolist(),
             image_size=obs.image_size.tolist(),camera_sha256=object_sha(dict(K=obs.K,T=obs.T_camera_from_world)))


def contacts(run,backbone,case,raw,D,masks,stats,identity):
 from PIL import Image,ImageDraw
 from render_motion_demo import fit,font
 cw,ch,head=300,390,90
 im=Image.new('RGB',(8*cw,2*ch+head+70),'white');draw=ImageDraw.Draw(im)
 draw.text((10,8),backbone.upper()+' | '+case['name']+' | nested support prefixes0..N-1',font=font(22),fill='black')
 draw.text((10,40),'TOP: deployment RGB. BOTTOM: actual RGB with original D plus additional S_i. Frame varies by support and is labelled.',font=font(18),fill='black')
 frames=[]
 for i in range(8):
  x=i*cw
  if i>=len(masks):
   draw.text((x+15,head+25),f'Support{i}: unavailable',font=font(18),fill='red');continue
  S=masks[i];active=np.where(S.any((1,2)))[0];t=int(active[len(active)//2])
  frames.append(dict(index=i,local_frame=t,native_frame_id=identity['native_frame_ids'][t],source_frame_id=identity['source_frame_ids'][t]))
  original=raw[t].copy();original[D[t]]=0;masked=original.copy();masked[S[t]]=0
  for row,array in enumerate([original,masked]):
   y=head+row*ch
   draw.text((x+6,y+4),f'S{i} '+('reused' if i<2 else 'new')+f' | frame {identity["source_frame_ids"][t]}',font=font(16),fill='black')
   im.paste(fit(array,(cw,ch-68),bg=(255,255,255)),(x,y+30))
   draw.text((x+6,y+ch-29),f'targets={stats[i]["target_count"]}; anchors={stats[i]["anchor_count"]}',font=font(14),fill='black')
 draw.text((10,head+2*ch+10),'Original0/1 tensors and mask files are unchanged; new supports have fresh RGB extraction and native frozen predictions. No3D labels.',font=font(18),fill='black')
 out=run/'input_visual'/backbone/(case['name']+'.jpg');out.parent.mkdir(parents=True,exist_ok=True);im.save(out,quality=94)
 item=dict(path=str(out),sha256=sha(out),backbone=backbone,case=case['name'],frames=frames,
           available_supports=len(masks),approved=False,actual_image_inspection=False)
 write(out.with_suffix('.json'),item)
 with (run/'input_visual/export.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  items=[read(p) for p in sorted((run/'input_visual').glob('*/*.json'))]
  write(run/'input_visual/export.json',dict(sheets=items,approved=False,actual_image_inspection=False,
          expected_cases=48,complete=len(items)==48,note='Actual image inspection is required; no automatic approval.'))
 return item


def prepare_duomo(case,run,folder,device):
 from motionttt.data.episode_bank import load_episode_bank,save_episode_bank,task_state
 from motionttt.ttt.inputs import load_inputs
 from motionttt.data.clip_dataset import load_observation_bundle
 from motionttt.paths import ProjectPaths
 from motionttt.workflow import provider_from_config,extractor_from_config,configs_for_episode
 from motionttt.backbones.diffusion_adapter import DiffusionAdapter
 from motionttt.backbones.proposal_cache import ProposalCache
 from motionttt.contracts import RecoveryTask
 from motionttt.observations.raster_occlusion import limb_raster,extract_raster
 from motionttt.observations.corruption import permitted_context
 from motionttt.data.local_episodes import _require_masked_evidence
 from motionttt.contracts import MaskedTask
 from motionttt.data.episodes import InsufficientObservations
 from motionttt.pose_recovery import runtime as rt
 base=case['bindings']['duomo'];row={k:base[k]['path'] for k in ['bank','cache']}
 row.update({k+'_sha256':base[k]['sha256'] for k in ['bank','cache']})
 ep,caches=load_inputs(row,device);_,metadata=load_episode_bank(row['bank'],'cpu')
 original_fingerprint=dict(support=[object_sha(task_state(s.task))+object_sha(s.target_mask) for s in ep.support],
                           cache=[object_sha(caches[f'support_{i}']) for i in range(2)],
                           final=object_sha(task_state(ep.final_task)),final_cache=object_sha(caches['final']),targets=object_sha(dataclasses.asdict(ep.targets)))
 obs=load_observation_bundle(case['bindings']['observations']['path'])
 raw,paths=input_rgb(case,obs);obs=dataclasses.replace(obs,rgb_paths=tuple(Path(p) for p in paths)).to(device)
 obs=dataclasses.replace(obs,uv=ep.targets.uv,confidence=ep.targets.confidence,reliable_visible=ep.O,
                         K=ep.targets.K,T_camera_from_world=ep.targets.T_camera_from_world,
                         image_size=ep.targets.image_size,timestamps=ep.targets.timestamps,frame_ids=ep.targets.frame_ids)
 D=load_mask(case['bindings']['deployment_mask']['path']) if case['dataset']=='bedlam' else np.zeros(raw.shape[:3],bool)
 masks=original_masks(case,'duomo',folder);targets=[];stats=[]
 for i,support in enumerate(ep.support):
  record=metadata['supports'][i];anchor=support.task.context.allowed
  item=target_stats(i,masks[i],support.target_mask,anchor,masks[:i],targets,raw,D,record)
  item.update(reused=True,construction_seconds=None,mask_path=str(folder/f'support_{i}.npz'),mask_sha256=sha(folder/f'support_{i}.npz'))
  stats.append(item);targets.append(support.target_mask.cpu().numpy())
 config=read(ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/frontend.json')
 paths_config=ProjectPaths.load();provider=provider_from_config(config,paths_config,torch.device(device))
 extractor=extractor_from_config(config,paths_config);extractor.set_cache_root(run/'cache/duomo_rgb')
 cache=ProposalCache(run/'cache/duomo_proposals');adapter=DiffusionAdapter(provider)
 settings=configs_for_episode(config,paths_config,obs)
 parts=torch.tensor(read(ROOT/'assets/topology/declared_body_parts.json')['vertex_to_part'],device=device)
 seed=int(hashlib.sha256(('ttt_support_count_v1/duomo/'+case['id']).encode()).hexdigest()[:8],16)%(2**31-1000000)
 policy=metadata['selection'];pid=policy['selected_part_id']
 durations=native_durations(metadata['supports'],'duomo')
 failures=[];attempts=0;frontend_seconds=0.;started=time.monotonic()
 try:
  while len(ep.support)<8 and attempts<256:
   i=len(ep.support);draw=seed+i*997+attempts*104729;attempts+=1;begin=time.monotonic()
   try:
    S,M,interval=limb_raster(obs,ep.O,parts,[pid],durations[i%2],draw)
    if mask_digest(S) in {mask_digest(x) for x in masks}:continue
    fresh=extract_raster(extractor,obs,ep.O&~M,D|S,seed=draw+10,margin=settings.pixel_margin)
    context=permitted_context(dataclasses.replace(fresh,reliable_visible=ep.O&~M),ep.O&~M,'rgb_local_occlusion')
    _require_masked_evidence(context,settings.min_context_points)
    with torch.no_grad():proposal,key=cache.get_or_compute(context,provider,seed=draw+1000,protocol='rgb_local_occlusion',metadata={'support_count_experiment':True,'mask_sha256':fresh.metadata['raster_mask_sha256']})
    task=MaskedTask(proposal,context,key,'rgb_local_occlusion').validate()
    prepared=adapter.prepare(task,draw+1000)
    mismatch=float((prepared['baseline_mesh']-task.proposal.mesh_world()).abs().max())
    if mismatch>=1e-5:raise RuntimeError('Fresh same-input baseline/cache differs: '+str(mismatch))
    ep=dataclasses.replace(ep,support=ep.support+[RecoveryTask(task,M)]).validate();caches[f'support_{i}']=prepared
    save_mask(folder/f'support_{i}.npz',S)
    item=target_stats(i,S,M,context.allowed,masks,targets,raw,D,interval)
    seconds=time.monotonic()-begin;frontend_seconds+=seconds
    item.update(reused=False,construction_seconds=seconds,mask_path=str(folder/f'support_{i}.npz'),mask_sha256=sha(folder/f'support_{i}.npz'),
                draw_seed=draw,native_prediction_seed=draw+1000,frontend_cache_key=extractor.last_cache_key,
                pixel_erasure_verified=fresh.metadata['pixel_erasure_verified'],baseline_cache_max_error=mismatch)
    stats.append(item);masks.append(S);targets.append(M.cpu().numpy());print('PREPARED_SUPPORT',case['name'],i,round(seconds,2),flush=True)
   except (InsufficientObservations,ValueError) as exc:
    if isinstance(exc,ValueError) and str(exc) not in ['No permitted real RGB frame is available for extraction','No permitted person was detected; dense correspondences cannot be fabricated']:raise
    failures.append(dict(index=i,draw_seed=draw,reason=str(exc),seconds=time.monotonic()-begin))
  assert original_fingerprint['support']==[object_sha(task_state(s.task))+object_sha(s.target_mask) for s in ep.support[:2]]
  assert original_fingerprint['cache']==[object_sha(caches[f'support_{i}']) for i in range(2)]
  assert original_fingerprint['final']==object_sha(task_state(ep.final_task)) and original_fingerprint['final_cache']==object_sha(caches['final'])
  bank=folder/'episode.pt';cf=folder/'cache.pt'
  save_episode_bank(bank,ep,dict(contains_labels=False,original_metadata=metadata,support_count_experiment=True,supports=stats))
  save(cf,dict(contains_labels=False,bank_sha256=sha(bank),caches=cpu_tree(caches)))
  return dict(bank=str(bank),bank_sha256=sha(bank),cache=str(cf),cache_sha256=sha(cf),supports=stats,
              failures=failures,attempts=attempts,frontend_seconds=frontend_seconds,preparation_seconds=time.monotonic()-started,
              original_tensor_fingerprints=original_fingerprint,original_first2_bitwise_verified=True,
              final_input_bitwise_verified=True,root_sha256=object_sha(torch.einsum('n,tnc->tc',caches['final']['root_weights'],caches['final']['baseline_mesh'])),
              native_policy=dict(part=pid,durations=durations,geometry='same historical single-limb PCA capsules',source=policy),
              _raw=raw,_D=D,_masks=masks,_identity=frame_identity(case,obs.to('cpu')))
 finally:adapter.close()


def prepare_genmo(case,run,folder,device):
 from motionttt.experiments.gem import runtime as rt
 from motionttt.experiments.gem.preparation import make_data
 from motionttt.backbones.gem.conditioning import GEMFrontend,support_raster,joint_hits
 from motionttt.backbones.gem.adapter import GEMAdapter
 from motionttt.data.clip_dataset import load_observation_bundle
 from motionttt.ttt.episodic import AdaptationFailure
 from motionttt.ttt.episodic import restrict_recovery_observations
 base=case['bindings']['genmo'];source=base['episode'];assert sha(source['path'])==source['sha256']
 ep=torch.load(source['path'],map_location='cpu',weights_only=True);original=object_sha(ep)
 prefix=[object_sha(s) for s in ep['supports']];final_sha=object_sha(ep['final'])
 record=read(base['receipt']['path']);obs=load_observation_bundle(case['bindings']['observations']['path'])
 raw,paths=input_rgb(case,obs)
 obs=dataclasses.replace(obs,K=ep['final']['K'],T_camera_from_world=ep['final']['T_camera_from_world'],frame_ids=ep['frame_ids'],timestamps=ep['timestamps'])
 D=load_mask(case['bindings']['deployment_mask']['path']) if case['dataset']=='bedlam' else np.zeros(raw.shape[:3],bool)
 masks=original_masks(case,'genmo',folder);legal_ep=restrict_recovery_observations(ep)
 O=legal_ep['reliable_visible'].numpy();uv=ep['target_uv'].numpy()
 original_kp=np.concatenate([uv,ep['target_confidence'].numpy()[...,None]],axis=-1)
 targets=[];stats=[]
 for i,support in enumerate(legal_ep['supports']):
  item=target_stats(i,masks[i],support['target_mask'],support['anchors'],masks[:i],targets,raw,D,record['support'][i])
  item.update(reused=True,construction_seconds=None,mask_path=str(folder/f'support_{i}.npz'),mask_sha256=sha(folder/f'support_{i}.npz'))
  stats.append(item);targets.append(support['target_mask'].numpy())
 cfg=rt.config();a=GEMAdapter(cfg);frontend=GEMFrontend(cfg['upstream_root'],ROOT/'assets')
 boxes=dict(bbx_xys=ep['final']['batch']['bbx_xys'][0],image_shape=raw.shape[1:3]);cal=dict(K=ep['final']['K'],T_camera_from_world=ep['final']['T_camera_from_world'])
 fps=1/float(np.median(np.diff(ep['timestamps'].numpy())))
 durations=native_durations(record['support'],'genmo');parts=[s['selected_part'] for s in record['support']]
 seed=int(hashlib.sha256(('ttt_support_count_v1/genmo/'+case['id']).encode()).hexdigest()[:8],16)%(2**31-1000000)
 failures=[];attempts=0;frontend_seconds=0.;started=time.monotonic()
 try:
  while len(ep['supports'])<8 and attempts<256:
   i=len(ep['supports']);draw=seed+i*997+attempts*104729;attempts+=1;begin=time.monotonic()
   try:
    S,M,info=support_raster(original_kp,O,boxes,durations[i%2],fps,draw,parts[i%2])
    if mask_digest(S) in {mask_digest(x) for x in masks}:continue
    rgb=raw.copy();rgb[D|S]=0;hint=O&~joint_hits(uv,S)
    fresh=frontend.extract(rgb,uv,hint);fresh_data,visible=make_data(fresh,obs,D|S)
    anchors=O&visible&~joint_hits(uv,S)
    if (M.any(1)&~anchors.any(1)).any():raise AdaptationFailure('No fresh support anchors at target frame')
    role=a.prepare_role(fresh_data,cal,draw+1000)
    ep['supports'].append(dict(role=role,target_mask=torch.from_numpy(M),anchors=torch.from_numpy(anchors)))
    save_mask(folder/f'support_{i}.npz',S)
    seconds=time.monotonic()-begin;frontend_seconds+=seconds
    item=target_stats(i,S,M,anchors,masks,targets,raw,D,info)
    item.update(reused=False,construction_seconds=seconds,mask_path=str(folder/f'support_{i}.npz'),mask_sha256=sha(folder/f'support_{i}.npz'),
                draw_seed=draw,native_prediction_seed=draw+1000,frontend_pixel_sha256=fresh['pixel_sha256'],pixel_erasure_verified=True)
    assert item['pixel_sha256']==fresh['pixel_sha256']
    stats.append(item);masks.append(S);targets.append(M);print('PREPARED_SUPPORT',case['name'],i,round(seconds,2),flush=True)
   except AdaptationFailure as exc:failures.append(dict(index=i,draw_seed=draw,reason=str(exc),seconds=time.monotonic()-begin))
  assert prefix==[object_sha(s) for s in ep['supports'][:2]] and final_sha==object_sha(ep['final'])
  path=folder/'episode.pt';save(path,cpu_tree(ep))
  return dict(episode=str(path),episode_sha256=sha(path),supports=stats,failures=failures,attempts=attempts,
              frontend_seconds=frontend_seconds,preparation_seconds=time.monotonic()-started,
              original_tensor_fingerprints=dict(entire_original_episode=original,support=prefix,final=final_sha),
              original_first2_bitwise_verified=True,final_input_bitwise_verified=True,
              new_support_qualification=legal_ep['observation_view'],
              root_sha256=object_sha(ep['final']['root_camera']),native_policy=dict(parts=parts,durations=durations,geometry='native GEM capsules'),
              _raw=raw,_D=D,_masks=masks,_identity=frame_identity(case,obs))
 finally:a.close()


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--backbone',choices=['duomo','genmo'],required=True);parser.add_argument('--case',required=True)
 parser.add_argument('--device',default='cuda:0');parser.add_argument('--output-root',type=Path,default=DEFAULT_RUN)
 args=parser.parse_args();run=args.output_root.resolve();folder=run/'prepared'/args.backbone/args.case;folder.mkdir(parents=True,exist_ok=True)
 case=read(PANEL_RUN/'cases'/(args.case+'.json'));source_sha=sha(__file__)
 binding=dict(case_sha256=sha(PANEL_RUN/'cases'/(args.case+'.json')),source_sha256=source_sha,
              original2refs=case['bindings'][args.backbone],backbone=args.backbone,
              requested_supports=8,selection='same original part/duration policy, nested prefixes, no GT, at most256 deterministic mask proposals',
              N1_note='The first original support only; half/full duration composition differs when original supports have distinct durations.')
 with (folder/'lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  rp=folder/'receipt.json'
  if rp.exists():
   old=read(rp)
   if old['binding']!=binding and not compatible_source_migration(run,args.backbone,args.case,old,binding):raise ValueError('Prepared bank binding changed; explicit version migration is required')
   for key in ['bank','cache','episode']:
    if key in old:assert sha(old[key])==old[key+'_sha256']
   print('VERIFIED_PREPARED',args.backbone,args.case,old['available_supports']);return
  torch.cuda.set_device(torch.device(args.device));torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  from motionttt.experiments.gem.inference import forbid_labels
  begin=time.monotonic()
  with forbid_labels():result=(prepare_duomo if args.backbone=='duomo' else prepare_genmo)(case,run,folder,args.device)
  raw,D,masks,identity=[result.pop(k) for k in ['_raw','_D','_masks','_identity']]
  visual=contacts(run,args.backbone,case,raw,D,masks,result['supports'],identity)
  result.update(schema_version='ttt_support_prepare_v1',case=case['name'],id=case['id'],backbone=args.backbone,
                binding=binding,original2refs=case['bindings'][args.backbone],case_descriptor=case,
                original_inputs_reused=True,available_supports=len(result['supports']),requested_supports=8,
                complete=True,status='ready' if len(result['supports'])==8 else 'partial_supports',labels_read=False,contains_labels=False,
                support_order=list(range(len(result['supports']))),frame_identity=identity,input_visual=visual,
                total_seconds=time.monotonic()-begin,source_sha256=source_sha,
                cost_note='Shared maximum8-support preparation. Original0/1 reused; extraction time not remeasured. frontend_seconds is the sum of successful new support construction_seconds, including RGB extraction and native baseline/cache generation; it is not isolated frontend-only time. Failed attempt times are separately recorded. Do not charge whole8-bank preparation independently to every N.')
  for k,v in case['bindings'][args.backbone].items():
   if isinstance(v,dict) and 'path' in v:assert sha(v['path'])==v['sha256'],'Original input file changed'
  write(rp,result);print('PREPARATION_COMPLETE',args.backbone,args.case,result['available_supports'],round(result['total_seconds'],2),flush=True)


if __name__=='__main__':main()
