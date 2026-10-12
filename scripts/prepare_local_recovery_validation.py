"""Bounded RGB pilot preparation; never open body labels in this process."""
from pathlib import Path
import argparse,sys,json,copy,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config,extractor_from_config,cache_from_config,configs_for_episode
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.local_episodes import build_local_episode
from motionttt.data.episode_bank import save_episode_bank,load_episode_bank
from motionttt.runtime import sha256_file
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_training_pilot_v1')
OUT=ROOT/'assets/preparation/local_recovery_v2'
def main():
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);a=p.parse_args()
 torch.set_num_threads(2);torch.cuda.set_device(0)
 if torch.cuda.device_count()!=1:raise ValueError('Expose exactly one GPU per preparer')
 paths=ProjectPaths.load();config=json.loads((ROOT/'configs/experiments/local_recovery_v2.json').read_text())
 front=json.loads(Path(config['extractor']['config']).read_text());front.update(ambiguous_frame_policy="exclude",geometry_consistency=True,geometry_shift_fraction=.03,geometry_consistency_max_fraction=.015)
 OUT.mkdir(parents=True,exist_ok=True);frontpath=OUT/f'frontend_{a.rank}.json';frontpath.write_text(json.dumps(front,indent=2))
 config['extractor']['config']=str(frontpath)
 extractor=extractor_from_config(config,paths);provider=provider_from_config(config,paths,torch.device('cuda'));cache=cache_from_config(paths)
 rows=[json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines() if x.strip()]
 jobs=[]
 for i,row in enumerate(rows):
  bands=('upper','lower','side') if row['split']=='validation' else (('upper','lower','side')[i%3],)
  for j,band in enumerate(bands):jobs.append((i,row,band,j))
 if a.limit:jobs=jobs[:a.limit]
 results=[];failures=[]
 for i,row,band,j in jobs[a.rank::a.workers]:
  taskid=row['candidate_id']+'_'+band
  try:
   start=time.time();obs=load_observation_bundle(row['observations']).to('cuda')
   cfg=copy.deepcopy(config);cfg['episode']['local_band']=band
   seed=20261004+i*10000+j*100
   episode,plans=build_local_episode(obs,provider,configs_for_episode(cfg,paths,obs),extractor=extractor,cache=cache,seed=seed)
   metadata={'clip_id':obs.clip_id,'candidate_id':row['candidate_id'],'observations_sha256':row['observations_sha256'],
       'episode_config':cfg['episode'],'seed':seed,'pixel_plan':plans,'provider':provider.fingerprint(),'extractor':extractor.fingerprint(),
       'protocol_version':'local_recovery_v2','contains_labels':False}
   metadata=json.loads(json.dumps(metadata,sort_keys=True,allow_nan=False))
   path=ROOT/'assets/cache/episodes/local_recovery_v2'/(taskid+'.pt');save_episode_bank(path,episode,metadata)
   restored,_=load_episode_bank(path);torch.testing.assert_close(restored.targets.uv,episode.targets.uv.cpu(),atol=0,rtol=0)
   record={'task_id':taskid,'clip_id':obs.clip_id,'candidate_id':row['candidate_id'],'split':row['split'],
       'deployment_seconds':cfg['episode']['deployment_seconds'],'band':band,'path':str(path),'sha256':sha256_file(path),
       'metadata':metadata,'seconds':time.time()-start,'labels_read':False,
       'feature_frames':int(episode.final_task.context.feature_allowed.sum())}
   results.append(record);print(json.dumps({'task_id':taskid,'prepared':True,'seconds':record['seconds'],'O_points':int(episode.O.sum())}),flush=True)
  except Exception as exc:
   failures.append({'task_id':taskid,'error':str(exc),'type':type(exc).__name__});traceback.print_exc()
  (OUT/f'worker_{a.rank}.json').write_text(json.dumps({'records':results,'failures':failures},indent=2))
 if failures:raise RuntimeError(f'{len(failures)} preparation failures; see worker report')
if __name__=='__main__':main()
