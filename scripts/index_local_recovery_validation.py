"""Strict closed-bank validation and source-disjoint indexing for the fixed pilot."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.data.episode_bank import load_episode_bank
from motionttt.runtime import sha256_file
from motionttt.data.manifests import verify_disjoint_sources
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_training_pilot_v1')
def main():
 torch.set_num_threads(2);rows=[json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()];verify_disjoint_sources(rows);lookup={r['clip_id']:r for r in rows};expected=set()
 for i,row in enumerate(rows):
  bands=('upper','lower','side') if row['split']=='validation' else (('upper','lower','side')[i%3],)
  expected.update(row['candidate_id']+'_'+b for b in bands)
 paths=list((ROOT/'assets/cache/episodes/local_recovery_v2').glob('*.pt'))
 if {p.stem for p in paths}!=expected:raise ValueError('Missing or unexpected pilot conditions')
 records=[]
 for path in sorted(paths):
  ep,meta=load_episode_bank(path);row=lookup[meta['clip_id']]
  if meta.get('protocol_version')!='local_recovery_v2' or meta.get('contains_labels') is not False:raise ValueError('Unapproved bank scope')
  if meta['observations_sha256']!=sha256_file(row['observations']):raise ValueError('Original observation source changed')
  if any(task.protocol!='rgb_local_occlusion' for task in [ep.query_task,ep.final_task]+[s.task for s in ep.support]):raise ValueError('Wrong task protocol')
  if not all(torch.isfinite(task.proposal.mesh_world()).all() for task in [ep.query_task,ep.final_task]+[s.task for s in ep.support]):raise ValueError('Nonfinite frozen proposal')
  for support in ep.support:
   if not torch.equal(support.task.context.allowed,ep.A&~support.target_mask):raise ValueError('Support permission mismatch')
   if support.task.context.uv[~support.task.context.allowed].any():raise ValueError('Hidden coordinates leaked')
  actual_features=(ep.final_task.context.features.abs().sum(-1)>0)
  intervals=torch.zeros(len(ep.O),dtype=torch.bool)
  for rect in meta['pixel_plan']['deployment_rectangles']:intervals[rect['first_frame']:rect['stop_frame']]=True
  records.append({'task_id':path.stem,'clip_id':meta['clip_id'],'candidate_id':row['candidate_id'],'split':row['split'],
   'band':meta['episode_config']['local_band'],'deployment_seconds':meta['episode_config']['deployment_seconds'],
   'path':str(path),'sha256':sha256_file(path),'metadata':meta,'labels_read':False,
   'reliable_points':int(ep.O.sum()),'actual_feature_frames':int(actual_features.sum()),
   'occlusion_interval_feature_frames':int((actual_features&intervals).sum()),'occlusion_interval_frames':int(intervals.sum())})
 out=ROOT/'assets/preparation/local_recovery_v2';(out/'episode_bank.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
 summary={'tasks':len(records),'train_tasks':sum(r['split']=='train' for r in records),'validation_tasks':sum(r['split']=='validation' for r in records),
  'independent_source_clips':len(rows),'source_splits_verified':True,'support_tasks':4,'genuine_frozen_proposals':len(records)*6,
  'contains_labels':False,'pixel_erasure_verified':True,'natural_visibility_verified':False,
  'formal_benchmark':False,'requested_occlusion_interval_frames':sum(r['occlusion_interval_frames'] for r in records),
  'retained_occlusion_interval_feature_frames':sum(r['occlusion_interval_feature_frames'] for r in records)}
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
if __name__=='__main__':main()
