"""Offline full SMPL-X references, checked against the existing 595-point GT."""
from pathlib import Path
import sys,json,argparse
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import write
from motionttt.paths import ProjectPaths
from motionttt.data.preparation import bedlam_source_records,load_topology,_sparse_surface
from motionttt.data.body_projection import find_gendered_models,inspect_model,load_animation_frames,build_model,generate_animation_geometry
from motionttt.data.scene_geometry import body_motion_reference,body_motion_to_scene_world,camera_from_scene_world
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.runtime import sha256_file

def prepare(rank,workers,dataset):
 torch.set_num_threads(2);paths=ProjectPaths.load();datasets=paths.dataset_root/'BEDLAM/prepared'
 names=[('motionttt_formal_v1',ROOT/'configs/data/bedlam_formal.json'),('motionttt_confirmation_v2',ROOT/'assets/preparation/confirmation_v2/data_config.json')] if dataset=='development' else [('motionttt_paper_sealed_v3',ROOT/'assets/preparation/paper_sealed_v3/data_config.json')]
 specs={g:inspect_model(g,p) for g,p in find_gendered_models(paths.asset('body_models/smplx_v1_1')).items()}
 for name,cp in names:
  config=json.loads(cp.read_text());mapping,_,_,_,topology=load_topology(config,paths,ROOT/'assets/preparation/full_body_labels'/name)
  sources={r['clip_id']:r for r in bedlam_source_records(config,paths)};rows=[json.loads(x) for x in (datasets/name/'manifests/clips.jsonl').read_text().splitlines() if json.loads(x)['split']!='train']
  for row in rows[rank::workers]:
   out=datasets/name/'full_labels'/(row['candidate_id']+'.npz');out.parent.mkdir(exist_ok=True)
   if out.exists():assert sha256_file(out)==json.loads(out.with_suffix('.json').read_text())['sha256'];continue
   source=sources[row['clip_id']];assert source['motion_sha256']==row['motion_sha256'];ref=body_motion_reference(source['body']);t=row['frame_count'];ids=np.arange(t);anim=load_animation_frames(source['motion'],ids,ref.start_frame);spec=specs[anim['gender']];assert sha256_file(spec.path)==row['model_sha256'];model=build_model(spec,len(anim['betas']),t,'cpu');verts,_=generate_animation_geometry(model,anim,'cpu');world=body_motion_to_scene_world(verts,source['body'])
   with np.load(source['scene_record']['camera'],allow_pickle=False) as z:first=torch.as_tensor(camera_from_scene_world(z['camera_location_unreal_cm'],z['camera_yaw_pitch_roll_deg'])[0],dtype=torch.float32)
   scene=torch.as_tensor(world,dtype=torch.float32)
   # Match the immutable sparse-label producer: CPU body, interpolation first,
   # then its annotated first-camera affine transform. Keep the strict gate.
   sparse=_sparse_surface(mapping,scene)@first[:3,:3].T+first[:3,3]
   world=scene@first[:3,:3].T+first[:3,3];lab=load_motion_labels(row['labels'],torch.arange(t));error=float((sparse-lab.mesh_world).abs().max());assert error<1e-5,(row['candidate_id'],error)
   commute_error=float((_sparse_surface(mapping,world)-sparse).abs().max());roundoff_bound=32*torch.finfo(torch.float32).eps*max(1.,float(scene.abs().max()),float(first[:3,3].abs().max()))
   assert commute_error<=roundoff_bound and commute_error<1e-4,'Full/sparse affine-interpolation discrepancy exceeds FP32 bound'
   np.savez_compressed(out,vertices_world=world.numpy(),faces=np.asarray(model.faces),root_world=lab.root_world.numpy(),frame_ids=ids,metadata_json=json.dumps({'motion_sha256':source['motion_sha256'],'body_model_sha256':sha256_file(spec.path),'official_body_identity_verified':False,'coordinate_system':'first-camera-relative world','labels_only':True}));write(out.with_suffix('.json'),{'sha256':sha256_file(out),'sparse_reference_max_abs_m':error,'full_sparse_interpolation_roundoff_m':commute_error,'roundoff_bound_m':roundoff_bound,'body_compute':'canonical CPU','interpolation_order':'before first-camera transform for strict reference bridge','original_labels_sha256':row['labels_sha256'],'source_motion_sha256':source['motion_sha256'],'model_sha256':sha256_file(spec.path)});print('full labels',row['candidate_id'],error,flush=True);del model;torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=2);p.add_argument('--dataset',choices=['development','sealed'],default='development');x=p.parse_args();prepare(x.rank,x.workers,x.dataset)
