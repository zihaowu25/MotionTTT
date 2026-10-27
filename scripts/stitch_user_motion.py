"""Join disjoint owned predictions from fixed test-video windows without pose edits."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
STEPS=[0,3,5,10,20]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 p=Path(p);q=p.with_suffix('.partial');q.write_text(json.dumps(d,indent=2));q.replace(p)
def save(p,**v):
 q=p.with_suffix('.partial')
 with q.open('wb') as f:np.savez_compressed(f,**v)
 q.replace(p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--chunks',required=True);ap.add_argument('--output',required=True);ap.add_argument('--backbone',required=True);a=ap.parse_args()
 plan=read(a.plan);dest=Path(a.output);dest.mkdir(parents=True,exist_ok=True);chunks=Path(a.chunks);n=plan['frames'];assert n==650
 coverage=np.zeros(n,np.int32);provenance=[];snapshots={k:[] for k in STEPS};faces=None;fallback={k:[] for k in STEPS}
 for job in plan['jobs']:
  folder=chunks/f"chunk{job['index']:03d}";rp=folder/'receipt.json';r=read(rp);assert r['complete']
  assert not r.get('labels_read_online',False) and not r.get('labels_read',False)
  start,stop=job['first_frame'],job['stop_frame'];lo,hi=job['ownership_first_frame'],job['ownership_stop_frame'];local=np.arange(lo-start,hi-start);coverage[lo:hi]+=1
  refs={}
  for k in STEPS:
   p=folder/f'k{k:02d}.npz';rec=read(p.with_suffix('.json'));expected=rec.get('prediction_sha256',rec.get('sha256'));assert sha(p)==expected
   with np.load(p,allow_pickle=False) as z:d={q:z[q].copy() for q in ['vertices_world','root_world','faces','K','T_camera_from_world','frame_ids','timestamps']}
   assert len(d['vertices_world'])==stop-start
   assert np.array_equal(d['frame_ids'],np.arange(start,stop)) or np.array_equal(d['frame_ids'],np.arange(stop-start))
   assert np.allclose(d['timestamps']-d['timestamps'][0],np.asarray(plan['timestamps'][start:stop])-plan['timestamps'][start],rtol=0,atol=1e-6)
   assert all(np.isfinite(d[q]).all() for q in ['vertices_world','root_world','K','T_camera_from_world'])
   if faces is None:faces=d['faces']
   assert np.array_equal(faces,d['faces'])
   snapshots[k].append({q:d[q][local] for q in ['vertices_world','root_world','K','T_camera_from_world']})
   status=rec.get('status','ready')
   if status not in ['ready','complete']:fallback[k].append(dict(start=lo,stop=hi,status=status,reason=rec.get('fallback_reason')))
   refs[str(k)]=dict(path=str(p),sha=expected,status=status)
  provenance.append(dict(index=job['index'],context=[start,stop],ownership=[lo,hi],receipt_sha=sha(rp),predictions=refs))
 assert (coverage==1).all(),'Owned frame omission/duplication'
 native_roots=None;variants={}
 for k in STEPS:
  data={q:np.concatenate([x[q] for x in snapshots[k]],axis=0) for q in ['vertices_world','root_world','K','T_camera_from_world']}
  if native_roots is None:native_roots=data['root_world'].copy()
  assert np.array_equal(data['root_world'],native_roots)
  p=dest/f'k{k:02d}.npz';save(p,**data,faces=faces,frame_ids=np.arange(n),timestamps=np.asarray(plan['timestamps'],dtype=np.float64))
  r=dict(complete=True,step=k,status='partial_fallback' if fallback[k] else 'ready',fallback_intervals=fallback[k],frames=n,vertices=data['vertices_world'].shape[1],prediction_sha256=sha(p),sha256=sha(p),root_exact=True,labels_read_online=False)
  write(p.with_suffix('.json'),r);variants[f'{k:02d}']=r
 info=dict(video=plan['video'],video_sha256=plan['video_sha256'],rgb_paths=plan['rgb_paths'],deployment_mask_path=None,known_camera=False,camera_source=plan['camera_source'],camera_definition=plan['camera_definition'])
 write(dest/'input.json',info)
 case=dict(name='05_user_test',id='USER_TEST_full650',dataset='user',scene='User supplied video; foreground person per frame',source='User test.mp4; unknown camera; no independent 3D GT',display_frames=[0,90,300,540,649],window_boundaries=[120,240,360,480,600],camera_note='Unknown camera: focal=max(W,H), principal center, static extrinsics identity',chunk_policy=plan['chunk_policy'],ground_truth_available=False)
 write(dest/'case.json',case)
 write(dest/'metrics.json',dict(accuracy_metrics_available=False,ground_truth_available=False,by_step={f'{k:02d}':{} for k in STEPS},framewise={f'{k:02d}':{} for k in STEPS},reason='No independent 3D labels; image overlay is qualitative only'))
 write(dest/'receipt.json',dict(complete=True,backbone=a.backbone,variants=variants,labels_read=False,labels_read_online=False,frames=n,root_exact=True,frozen_root_exact=True,steps=STEPS,
  trace_scope='Each owned window has a separate W0 reset; step number is per-window online SGD count',chunks=provenance,source_plan_sha=sha(a.plan),source_video_sha=plan['video_sha256'],stitch_source_sha=sha(__file__),pose_or_camera_adjustment=False,overlap_blending=False,
  input=info,window_boundaries=case['window_boundaries'],camera_source=plan['camera_source'],ground_truth_available=False,completed=time.time()))
 print('STITCHED_ALL650_FRAMES_NO_DUPLICATION',a.backbone,flush=True)
if __name__=='__main__':main()
