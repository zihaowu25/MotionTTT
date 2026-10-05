"""Auxiliary full-body and 21-joint metrics from sealed paired predictions."""
from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write
from paper_unavailable import unavailable,na_metrics
from motionttt.runtime import sha256_file
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster

rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']!='train'];labels=json.loads((OUT/'offline_labels.json').read_text());records=[]
for r in rows:
 if unavailable(r):
  receipt=json.loads((OUT/'predictions'/r['job']['id']/'receipt.json').read_text());assert receipt['input_unavailable'];records.append({'id':r['job']['id'],'source_group':r['job']['source_group'],'input_unavailable':True,'reason':r['reason'],'metrics':na_metrics(receipt['variants'],body=True)});continue
 ep,_=load_episode_bank(r['bank']);label=labels[r['job']['row']['candidate_id']];lab=load_motion_labels(label['labels'],ep.targets.frame_ids);obs=load_observation_bundle(label['observations']);gtroot=lab.root_world.numpy();full_path=Path(label['labels']).parent.parent/'full_labels'/Path(label['labels']).name
 assert sha256_file(full_path)==json.loads(full_path.with_suffix('.json').read_text())['sha256']
 with np.load(full_path,allow_pickle=False) as z:gtfull=z['vertices_world'];assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
 uv,_,legal=project_world(torch.as_tensor(gtfull),ep.targets);hidden=points_in_raster(uv,load_mask(Path(r['bank']).parent/'deployment.npz'))&legal;record={'id':r['job']['id'],'source_group':r['job']['source_group'],'metrics':{},'joint_definition':'released 21-point lod regressor, root index12; not official benchmark MPJPE','centering':'shared 595-point root definition, not per-frame Procrustes','body_GT_sparse_bridge_passed':True}
 receipt=json.loads((OUT/'predictions'/r['job']['id']/'receipt.json').read_text());assert receipt['complete']
 for name,meta in receipt['variants'].items():
  raw=OUT/'predictions'/r['job']['id']/(name+'.npz');body=OUT/'body_predictions'/r['job']['id']/(name+'.npz');assert sha256_file(raw)==meta['sha256'];assert sha256_file(body)==json.loads(body.with_suffix('.json').read_text())['sha256']
  with np.load(raw,allow_pickle=False) as z:root=z['root_world'];mesh=z['centered_mesh']
  with np.load(body,allow_pickle=False) as z:full=z['vertices_world']
  fullerr=np.linalg.norm((full-root[:,None])-(gtfull-gtroot[:,None]),axis=-1)*1000;joints=np.einsum('jn,tnc->tjc',obs.joint_regressor.numpy(),mesh);gtj=(lab.joints_world-lab.root_world[:,None]).numpy();je=np.linalg.norm(joints-gtj,axis=-1)*1000
  m={'full_centered_pve_mm':float(fullerr.mean()),'full_hidden_pve_mm':float(fullerr[hidden.numpy()].mean()) if hidden.any() else None,'full_world_pve_mm':float(np.linalg.norm(full-gtfull,axis=-1).mean()*1000),'lod21_centered_mpjpe_mm':float(je[lab.joint_valid.numpy()].mean()),'full_hidden_points':int(hidden.sum())}
  deployment=r['metadata']['deployment'];times=[deployment['first_frame'],deployment['stop_frame']];dt=np.diff(ep.targets.timestamps.numpy());gv=np.diff((lab.mesh_world-lab.root_world[:,None]).numpy(),axis=0)/dt[:,None,None];pv=np.diff(mesh,axis=0)/dt[:,None,None];boundary=[float(np.linalg.norm(pv[t-1]-gv[t-1],axis=-1).mean()*1000) for t in times if 0<t<len(mesh)];m['boundary_velocity_error_mm_s']=float(np.mean(boundary)) if boundary else None;record['metrics'][name]=m
 records.append(record)
write(OUT/'evaluation/full_body_records.json',records);print('full-body and joint metrics',len(records),flush=True)
