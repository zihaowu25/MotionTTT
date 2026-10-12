"""Label-free local-pixel tasks for the frozen formal research dataset.

Failed observability is saved as an explicit static fallback for evaluation.
"""
from pathlib import Path
import argparse,copy,json,sys,time,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config,extractor_from_config,cache_from_config,configs_for_episode
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.local_episodes import build_local_episode,make_local_final_task
from motionttt.data.episodes import InsufficientObservations
from motionttt.data.episode_bank import save_episode_bank,load_episode_bank
from motionttt.observations.pixel_occlusion import rectangle_at
from motionttt.contracts import Episode
from motionttt.runtime import sha256_file
BANK_ROOT=ROOT/'assets/cache/episodes/formal_recovery_v1'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1');OUT=ROOT/'assets/preparation/formal_recovery_v1'
def js(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def unavailable_training_record(row,task_id,band,duration,seed,config_sha,reason,elapsed):
 if row['split']!='train':raise ValueError('An unavailable evaluation condition cannot be excluded')
 return {'task_id':task_id,'clip_id':row['clip_id'],'candidate_id':row['candidate_id'],
  'split':'train','band':band,'deployment_seconds':duration,'seed':seed,
  'path':None,'sha256':None,'metadata':{'observations_sha256':row['observations_sha256'],
   'config_sha256':config_sha,'contains_labels':False},'adaptation_eligible':False,
  'proposal_available':False,'fallback_reason':str(reason),'seconds':elapsed,
  'labels_read':False,'status':'unavailable_training_input'}

def validate_unavailable_training_record(record):
 if (record.get('status')!='unavailable_training_input' or record.get('split')!='train'
     or record.get('proposal_available') is not False or record.get('adaptation_eligible') is not False
     or record.get('path') is not None or record.get('sha256') is not None
     or record.get('labels_read') is not False or record['metadata'].get('contains_labels') is not False):
  raise ValueError('Invalid unavailable training record')

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--index-only',action='store_true');a=p.parse_args();torch.set_num_threads(2)
 rows=[json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()];config=json.loads(Path(a.config).read_text());jobs=[]
 for i,row in enumerate(rows):
  bands=('upper','lower','side') if row['split']!='train' else (('upper','lower','side')[i%3],)
  for j,band in enumerate(bands):
   duration=1.0 if row['split']!='train' or i%2 else .5
   task_id=row['candidate_id']+'_'+band+f'_H{duration:g}';jobs.append((i,row,band,j,duration,task_id))
 if a.index_only:
  records=[json.loads(p.read_text()) for p in sorted((OUT/'receipts').glob('*.json'))]
  if {r['task_id'] for r in records}!={j[-1] for j in jobs}:raise ValueError('Missing or unexpected formal recovery conditions')
  for r in records:
   if r.get('status')=='unavailable_training_input':
    validate_unavailable_training_record(r);continue
   if sha256_file(r['path'])!=r['sha256']:raise ValueError('Recovery bank changed')
   ep,meta=load_episode_bank(r['path'],expected_metadata=r['metadata'])
   if ep.labels is not None or bool(ep.support)!=r['adaptation_eligible']:raise ValueError('Invalid recovery-bank contract')
   for task in [ep.query_task,ep.final_task]+[x.task for x in ep.support]:
    if task.protocol!='rgb_local_occlusion' or task.context.uv[~task.context.allowed].any():raise ValueError('Hidden input leaked')
  js(OUT/'episode_bank.json',records);js(OUT/'summary.json',{'tasks':len(records),'source_clips':len(rows),'train_eligible':sum(r['split']=='train' and r['adaptation_eligible'] for r in records),'explicit_fallbacks':sum(not r['adaptation_eligible'] and r.get('proposal_available',True) for r in records),'unavailable_training_inputs':sum(r.get('proposal_available') is False for r in records),'counts':{s:sum(r['split']==s for r in records) for s in ['train','validation','test']},'contains_labels':False,'dataset_manifest_sha256':sha256_file(DATA/'manifests/clips.jsonl'),'config_sha256':sha256_file(a.config),'formal_benchmark':False});return
 if torch.cuda.device_count()!=1:raise ValueError('Expose one GPU per bank worker')
 torch.cuda.set_device(0)
 paths=ProjectPaths.load();extractor=extractor_from_config(config,paths);provider=provider_from_config(config,paths,torch.device('cuda'));cache=cache_from_config(paths)
 for i,row,band,j,duration,task_id in jobs[a.rank::a.workers]:
  receipt=OUT/'receipts'/(task_id+'.json')
  if receipt.exists():
   old=json.loads(receipt.read_text())
   if old['metadata']['observations_sha256']!=row['observations_sha256'] or old['metadata']['config_sha256']!=sha256_file(a.config):raise ValueError('Recovery receipt source changed')
   if old.get('status')=='unavailable_training_input':validate_unavailable_training_record(old)
   elif sha256_file(old['path'])!=old['sha256']:raise ValueError('Recovery receipt source changed')
   continue
  start=time.time();obs=load_observation_bundle(row['observations']).to('cuda');cfg=copy.deepcopy(config);cfg['episode'].update(local_band=band,deployment_seconds=duration);seed=20261004+i*10000+j*100;settings=configs_for_episode(cfg,paths,obs);reason=None
  try:ep,plans=build_local_episode(obs,provider,settings,extractor=extractor,cache=cache,seed=seed)
  except InsufficientObservations as exc:
   try:task,targets,H,O,V=make_local_final_task(obs,provider,settings,extractor=extractor,cache=cache,seed=seed)
   except InsufficientObservations as final_exc:
    result=unavailable_training_record(row,task_id,band,duration,seed,sha256_file(a.config),final_exc,time.time()-start)
    validate_unavailable_training_record(result);js(receipt,result);print(json.dumps({'task':task_id,'status':result['status'],'reason':result['fallback_reason']}),flush=True);del obs;continue
   ep=Episode([],task,task,targets,H,O,V,None).validate();reason=str(exc);plans={'deployment_rectangles':[rectangle_at(obs,duration,seed+1,band).__dict__],'contains_labels':False,'pixel_erasure_verified':True,'fallback_reason':reason}
  metadata={'clip_id':obs.clip_id,'candidate_id':row['candidate_id'],'observations_sha256':row['observations_sha256'],'episode_config':cfg['episode'],'seed':seed,'pixel_plan':plans,'provider':provider.fingerprint(),'extractor':extractor.fingerprint(),'protocol_version':'local_recovery_v2','dataset_version':'motionttt_formal_v1','config_sha256':sha256_file(a.config),'contains_labels':False}
  metadata=json.loads(json.dumps(metadata,sort_keys=True,allow_nan=False));dest=BANK_ROOT/(task_id+'.pt');save_episode_bank(dest,ep,metadata)
  result={'task_id':task_id,'clip_id':row['clip_id'],'candidate_id':row['candidate_id'],'split':row['split'],'band':band,'deployment_seconds':duration,'seed':seed,'path':str(dest),'sha256':sha256_file(dest),'metadata':metadata,'adaptation_eligible':bool(ep.support),'fallback_reason':reason,'seconds':time.time()-start,'labels_read':False};js(receipt,result);print(json.dumps({'task':task_id,'seconds':result['seconds'],'eligible':result['adaptation_eligible']}),flush=True);del ep,obs
if __name__=='__main__':main()
