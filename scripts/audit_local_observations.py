"""Fixed reliability audit: save all RGB observations before opening 3D references."""
from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.paths import ProjectPaths
from motionttt.workflow import extractor_from_config
from motionttt.data.clip_dataset import load_observation_bundle,save_observation_bundle,load_motion_labels
from motionttt.data.episode_bank import load_episode_bank
from motionttt.observations.pixel_occlusion import extract_local,points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
from motionttt.contracts import RecoveryTargets
from motionttt.losses.observation_recovery import project_world
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_training_pilot_v1')
NEW=DATA.parent/'motionttt_local_recovery_v2'
def main():
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(2)
 config=json.loads((ROOT/'configs/experiments/local_recovery_v2.json').read_text());front=json.loads(Path(config['extractor']['config']).read_text());front.update(ambiguous_frame_policy='exclude',geometry_consistency=True)
 temp=ROOT/f'assets/preparation/local_recovery_v2/audit_frontend_{a.rank}.json';temp.write_text(json.dumps(front));config['extractor']['config']=str(temp)
 extractor=extractor_from_config(config,ProjectPaths.load())
 rows={r['clip_id']:r for r in [json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()]}
 banks=[b for b in json.loads((ROOT/'assets/preparation/local_recovery_v2/episode_bank.json').read_text()) if b['split']=='validation' and b['band']=='upper'];results=[]
 for bank in banks[a.rank::a.workers]:
  row=rows[bank['clip_id']];obs=load_observation_bundle(row['observations']);ep,meta=load_episode_bank(bank['path'])
  rectangles=[FixedImageRectangle(**r) for r in meta['pixel_plan']['deployment_rectangles']];permission=obs.frame_valid[:,None].expand_as(obs.confidence)
  evidence={}
  for mode in ('strict','base'):
   extractor.plugin.config['geometry_consistency']=mode=='strict'
   fresh=extract_local(extractor,obs,permission,rectangles,seed=meta['seed']+10,margin=2.)
   path=NEW/'observations'/f"{bank['task_id']}_{mode}.npz";save_observation_bundle(fresh,path,overwrite=True);evidence[mode]=fresh
  assert torch.equal(ep.O,evidence['strict'].reliable_visible)
  # All inputs are exported. The reference is read only for reporting screen precision.
  labels=load_motion_labels(row['labels'],obs.frame_ids);uv,_,legal=project_world(labels.mesh_world,RecoveryTargets.from_observations(obs))
  for mode,fresh in evidence.items():
   mask=fresh.reliable_visible&legal&labels.label_valid
   error=torch.linalg.vector_norm(fresh.uv-uv,dim=-1);vals=error[mask]
   duration=points_in_rectangles(uv,obs.image_size,rectangles).any(-1)
   usable=fresh.features.abs().sum(-1)>0
   results.append({'task_id':bank['task_id'],'mode':mode,'points':int(mask.sum()),'coverage':float(mask.float().mean()),
      'mean_error_px':float(vals.mean()),'median_error_px':float(vals.median()),'p90_error_px':float(torch.quantile(vals,.9)),
      'outlier_gt_20px_fraction':float((vals>20).float().mean()),'actual_feature_frames':int(usable.sum()),
      'occluded_interval_feature_frames':int((usable&duration).sum()),'occluded_interval_frames':int(duration.sum()),
      'natural_visibility_verified':False,'threshold_selected_using_3d_labels':False})
  del labels
 out=ROOT/f'assets/preparation/local_recovery_v2/reliability_audit_{a.rank}.json';out.write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True)
if __name__=='__main__':main()
