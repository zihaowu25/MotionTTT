"""CPU-only offline labels and independent cameras for the frozen new-source panel.

No RGB or motion source is copied. The only online-compatible output is camera
calibration. Full and sparse labels are separate files and never online evidence.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import av
import numpy as np
import torch
from motionttt.contracts import MotionLabels
from motionttt.data.clip_dataset import save_motion_labels,load_motion_labels
from motionttt.data.body_projection import find_gendered_models,inspect_model,load_animation_frames,build_model,generate_animation_geometry
from motionttt.data.scene_geometry import body_motion_reference,body_motion_to_scene_world,camera_from_scene_world,project_scene_points,transform_scene_points
from motionttt.evaluation.paper_protocol import body_geometry,map_points,full_label_validity
from motionttt.paths import rebase_dataset_references
from motionttt.runtime import sha256_file as sha
RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1/data/new_source_repair'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM')
OUT=DATA/'prepared/motionttt_paper_new_sources_20261029'
CASES=['c000','c001','c002','c003','c005','c009','c021']
def read(p):return rebase_dataset_references(json.loads(Path(p).read_text()))
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def write(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)
def npz(p,**arrays):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 tmp.replace(p)
def bound():
 plan=read(RUN/'qualification_plan.json');selection=read(RUN/'seven_source_selection.json');review=read(RUN/'seven_source_correspondence_review.json')
 assert selection['complete'] and selection['selected_cases']==CASES and len(selection['rows'])==7
 assert review['complete'] and review['approved'] and review['all_seven_sheets_actually_viewed']
 assert review['qualification_plan']==ref(RUN/'qualification_plan.json') and review['selection']==ref(RUN/'seven_source_selection.json')
 for r in review['reviews']:
  assert sha(r['path'])==r['sha256'];q=read(r['path']);assert q['actual_image_inspection'] and (q.get('approved') is True or (q.get('projection_camera_time_correspondence_consistent') is True and q.get('official_target_identity_correspondence_consistent') is True))
  assert sha(q['export']['path'])==q['export']['sha256'] and sha(q['sheet']['path'])==q['sheet']['sha256']
 paths=['motionttt/data/body_projection.py','motionttt/data/scene_geometry.py','motionttt/data/clip_dataset.py','motionttt/evaluation/paper_protocol.py']
 binding=dict(script=ref(__file__),qualification_plan=ref(RUN/'qualification_plan.json'),selection=ref(RUN/'seven_source_selection.json'),
  visual_correspondence_review=ref(RUN/'seven_source_correspondence_review.json'),source_sha256={p:sha(ROOT/p) for p in paths})
 return selection,binding

def decode_clock(video,n,size):
 times=[]
 with av.open(str(video)) as container:
  for frame in container.decode(video=0):
   if frame.pts is None or frame.time_base is None:raise ValueError('Unknown real RGB PTS')
   if [frame.width,frame.height]!=list(size):raise ValueError('RGB orientation/size differs from camera')
   times.append(float(frame.pts*frame.time_base))
   if len(times)==n:break
 if len(times)!=n or not np.all(np.diff(times)>0):raise ValueError('RGB frame count or clock differs')
 return np.asarray(times,np.float64)

def materialize_one(case,row,binding,models,mapping,reg,geometry):
 begin=time.monotonic();receipt_path=OUT/'full_labels'/f'{case}.json'
 if receipt_path.exists():
  old=read(receipt_path)
  if old['binding']!=binding:raise ValueError('Materialization binding changed; explicit version required')
  for key in ['full','sparse','camera']:assert sha(old[key]['path'])==old[key]['sha256']
  assert old['complete'];return old
 c=row['candidate'];source=c['source'];scene=read(source['scene']);bodies=[r for r in scene['bodies'] if r['Body']==c['body']]
 if len(bodies)!=1:raise ValueError('Official body identity must join uniquely')
 body=bodies[0];reference=body_motion_reference(body)
 if str(reference.relative_path)!=c['relative_path']:raise ValueError('Official animation join differs')
 motion=DATA/'raw/motions/selected'/c['relative_path'];assert sha(motion)==c['motion_sha256'];assert sha(source['scene'])==source['scene_sha256'];assert sha(source['camera'])==source['camera_sha256'];assert sha(source['video'])==source['video_sha256']
 with np.load(source['camera'],allow_pickle=False) as z:
  if len(z['K'])!=source['frames']:raise ValueError('Source and independent camera length differ')
  n=min(120,len(z['K']));ids=np.arange(n,dtype=np.int64);K=z['K'][:n].astype(np.float64);sizes=z['image_size'][:n].astype(np.int64);times=z['timestamps'][:n].astype(np.float64)
  scene_camera=camera_from_scene_world(z['camera_location_unreal_cm'][:n],z['camera_yaw_pitch_roll_deg'][:n])
 if not np.array_equal(sizes,np.broadcast_to(sizes[0],sizes.shape)):raise ValueError('Variable RGB size unsupported')
 pts=decode_clock(source['video'],n,sizes[0]);clock_error=float(np.abs(pts-times).max())
 if clock_error>1e-4:raise ValueError('Source camera timestamps differ from actual decoded RGB PTS')
 animation=load_animation_frames(motion,ids,reference.start_frame);spec=models[animation['gender']]
 model=build_model(spec,len(animation['betas']),n,'cpu');vertices,_=generate_animation_geometry(model,animation,'cpu')
 source_frame_valid=np.isfinite(animation['poses']).all(1)&np.isfinite(animation['trans']).all(1)
 full_scene=body_motion_to_scene_world(vertices,body);first=scene_camera[0]
 full_world64=transform_scene_points(full_scene,first);full=full_world64.astype(np.float32)
 relative=scene_camera@np.linalg.inv(first);relative[0]=np.eye(4)
 # Full validity is constructed directly from source/motion validity and every
 # complete body's finite geometry. It never depends on sparse.any(valid).
 frame_valid=source_frame_valid&np.isfinite(full).all((1,2))
 label_valid=frame_valid[:,None]&np.isfinite(full).all(-1)
 if label_valid.shape!=(n,10475) or not label_valid.all():raise ValueError('Unexpected invalid official full body')
 sparse=map_points(full,mapping).astype(np.float32);joints=map_points(sparse,reg).astype(np.float32);root=joints[:,12]
 sparse_valid=frame_valid[:,None]&np.isfinite(sparse).all(-1);joint_valid=frame_valid[:,None]&np.isfinite(joints).all(-1)
 # Independently re-run the same three audit times with a three-frame SMPL-X
 # batch. Compare scene-world projections and the first-camera conversion.
 audit_ids=np.asarray([0,n//2,n-1]);audit=read(RUN/'projection'/case/'export.json');assert audit['video_frame_ids']==audit_ids.tolist()
 assert audit['reference_start_frame']==reference.start_frame and audit['motion']['sha256']==sha(motion) and audit['body_model']['sha256']==sha(spec.path)
 animation3=load_animation_frames(motion,audit_ids,reference.start_frame);model3=build_model(spec,len(animation3['betas']),3,'cpu');v3,_=generate_animation_geometry(model3,animation3,'cpu')
 scene3=body_motion_to_scene_world(v3,body);sparse3=map_points(scene3,mapping);uv3,depth3,positive3=project_scene_points(sparse3,scene_camera[audit_ids],K[audit_ids])
 uv_new,depth_new,positive_new=project_scene_points(sparse[audit_ids],relative[audit_ids],K[audit_ids]);finite=np.isfinite(uv3).all(-1)&np.isfinite(uv_new).all(-1)
 max_surface=float(np.max(np.abs(full_world64[audit_ids]-transform_scene_points(scene3,first))));max_px=float(np.abs(uv_new[finite]-uv3[finite]).max()) if finite.any() else None
 in_frame=positive3&(uv3[...,0]>=0)&(uv3[...,0]<sizes[audit_ids,None,0])&(uv3[...,1]>=0)&(uv3[...,1]<sizes[audit_ids,None,1])
 fractions=in_frame.mean(1);assert np.allclose(fractions,audit['in_frame_sparse_fraction'],atol=1e-12,rtol=0)
 if max_surface>5e-5 or max_px is None or max_px>.02 or not np.array_equal(positive3,positive_new):raise ValueError('Independent three-time geometry/projection differs beyond declared FP32 roundoff bound')
 bridge=float(np.max(np.abs(map_points(full,mapping)-sparse)))
 camera_path=OUT/'camera'/f'{case}.npz';sparse_path=OUT/'labels'/f'{case}.npz';full_path=OUT/'full_labels'/f'{case}.npz'
 npz(camera_path,K=K.astype(np.float32),T_camera_from_world=relative.astype(np.float32),image_size=sizes,frame_ids=ids,timestamps=pts,frame_valid=frame_valid,
  coordinate_system=np.asarray('first-camera-relative world'),source_camera_sha256=np.asarray(source['camera_sha256']))
 labels=MotionLabels(torch.from_numpy(sparse),torch.from_numpy(sparse_valid),root_world=torch.from_numpy(root),root_valid=torch.from_numpy(frame_valid),
  joints_world=torch.from_numpy(joints),joint_valid=torch.from_numpy(joint_valid));sparse_path.parent.mkdir(parents=True,exist_ok=True);save_motion_labels(labels,sparse_path,ids)
 load_motion_labels(sparse_path,torch.from_numpy(ids))
 metadata=dict(labels_only=True,coordinate_system='first-camera-relative world',motion_sha256=sha(motion),body_model_sha256=sha(spec.path),official_body_identity_verified=False,
  validity='explicit per-full-vertex finite geometry and official source/motion frame validity, including out-of-image points',source_frame_ids=animation['source_frame_ids'].tolist())
 npz(full_path,vertices_world=full,faces=np.asarray(model.faces,np.uint32),root_world=root,frame_ids=ids,timestamps=pts,label_valid=label_valid,frame_valid=frame_valid,
  metadata_json=np.asarray(json.dumps(metadata,sort_keys=True)))
 with np.load(full_path,allow_pickle=False) as z:fullcheck={k:z[k] for k in z.files}
 with np.load(sparse_path,allow_pickle=False) as z:sparsecheck={k:z[k] for k in z.files}
 validity,mode=full_label_validity(fullcheck,sparsecheck,{},sha(sparse_path),frame_valid);assert np.array_equal(validity,label_valid)
 result=dict(schema='paper_new_source_complete_body_materialization_v1',complete=True,case=case,identity=row['identity'],source_group=row['source_group'],binding=binding,
  full=ref(full_path),sparse=ref(sparse_path),camera=ref(camera_path),sha256=sha(full_path),original_labels_sha256=sha(sparse_path),
  video=ref(source['video']),source_motion=ref(motion),source_scene=ref(source['scene']),source_camera=ref(source['camera']),body_model=ref(spec.path),
  frames=n,source_video_frame_ids=ids.tolist(),source_motion_frame_ids=animation['source_frame_ids'].tolist(),reference_start_frame=reference.start_frame,
  model_official_identity_verified=False,pretrained_overlap_verified=False,source_record=row,
  validity_mode=mode,full_valid_vertices=int(label_valid.sum()),full_valid_frames=int(frame_valid.sum()),full_validity_derived_from_595=False,
  body_compute='CPU FP32 SMPL-X, float64 scene/first-camera transforms, stored FP32 geometry',torch_num_threads=torch.get_num_threads(),
  original_audit_export=ref(RUN/'projection'/case/'export.json'),independent_audit_frame_ids=audit_ids.tolist(),three_frame_surface_max_abs_m=max_surface,
  independent_scene_vs_first_camera_projection_max_abs_px=max_px,declared_surface_roundoff_bound_m=5e-5,declared_projection_roundoff_bound_px=.02,
  full_sparse_mapping_roundoff_m=bridge,in_frame_sparse_fraction=fractions.tolist(),RGB_camera_PTS_max_abs_s=clock_error,
  GT_used_only_for_offline_labels=True,online_observations_generated=False,GT_UV_or_bbox_exported=False,large_original_assets_copied=False,seconds=time.monotonic()-begin)
 write(receipt_path,result);return result

def main():
 argparse.ArgumentParser(description=__doc__).parse_args();torch.set_num_threads(2);selection,binding=bound();mapping,reg,rw,geometry=body_geometry()
 models={g:inspect_model(g,p) for g,p in find_gendered_models(ROOT/'assets/body_models/smplx_v1_1').items()};rows=[]
 for case,row in zip(CASES,selection['rows']):
  result=materialize_one(case,row,binding,models,mapping,reg,geometry);rows.append(dict(case=case,clip_id=row['identity'].replace('/','_'),identity=row['identity'],source_group=row['source_group'],
   dataset='BEDLAM',split='test',coordinate_system='first-camera-relative world',labels=result['sparse']['path'],labels_sha256=result['sparse']['sha256'],full_labels=result['full']['path'],full_labels_sha256=result['full']['sha256'],
   camera=result['camera']['path'],camera_sha256=result['camera']['sha256'],materialization_receipt=ref(OUT/'full_labels'/f'{case}.json'),frames=result['frames'],
   RGB_video=result['video'],source_motion_id=row['source_motion_id'],person_group_id=row['person_group_id'],recording_id=row['recording_id'],camera_group_id=row['camera_group_id'],
   motion_sha256=row['motion_sha256'],source_motion_frame_ids=result['source_motion_frame_ids'],model_official_identity_verified=False,pretrained_overlap_verified=False,online_observations_generated=False))
  write(RUN/'materialization_status.json',dict(complete=False,done=len(rows),expected=7,binding=binding));print('MATERIALIZED',case,result['frames'],result['three_frame_surface_max_abs_m'],result['independent_scene_vs_first_camera_projection_max_abs_px'],flush=True)
 folder=OUT/'manifests';folder.mkdir(parents=True,exist_ok=True);manifest=folder/'labels.jsonl';tmp=manifest.with_suffix('.partial');tmp.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in rows));tmp.replace(manifest)
 receipt=dict(complete=True,scope='offline labels and camera only; frontend/TTT evaluation not implied',binding=binding,manifest=ref(manifest),cases=CASES,total_frames=sum(r['frames'] for r in rows),records=rows,
  new_files_total_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),large_original_assets_copied=False,GT_UV_or_bbox_exported=False)
 write(OUT/'manifests/materialization.json',receipt);write(RUN/'materialization_status.json',dict(complete=True,done=7,expected=7,manifest=ref(manifest),receipt=ref(OUT/'manifests/materialization.json')))
 print('COMPLETE',manifest,sha(manifest),flush=True)
if __name__=='__main__':main()
