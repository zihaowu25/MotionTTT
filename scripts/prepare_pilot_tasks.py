"""Multi-process frozen RGB and per-mask task preparation for the reviewed pilot."""
from pathlib import Path
import argparse,json,sys,copy,time,gc,dataclasses
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy as np
from motionttt.paths import ProjectPaths
from motionttt.backbones.external_rgb_extractor import factory
from motionttt.workflow import read_experiment,provider_from_config,cache_from_config,build_from_observations,configure_extractor_cache
from motionttt.data.clip_dataset import save_observation_bundle,load_observation_bundle
from motionttt.data.manifests import sha256_file
from motionttt.observations.reliability import ReliabilityConfig,reliable_mask
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_training_pilot_v1');ASSET=ROOT/'assets/preparation/training_pilot_v1'
def write(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args();torch.set_num_threads(2)
 paths=ProjectPaths.load();config=read_experiment(ROOT/'configs/experiments/training_pilot_v1.json',paths);device=torch.device('cuda');torch.cuda.set_per_process_memory_fraction(.6)
 inputs=json.loads((DATA/'manifests/input_clips.json').read_text());indices={}
 for split in ['train','validation']:
  for i,row in enumerate(x for x in inputs if x['split']==split):indices[row['clip_id']]=i
 provider=provider_from_config(config,paths,device);cache=cache_from_config(paths);front=factory(json.loads(Path(inputs[0]['frontend_config']).read_text()));front.plugin._load_models();extractor=configure_extractor_cache(front.masked_extractor,paths);out=[];banks=[]
 for item in inputs[a.rank::a.workers]:
  start=time.perf_counter();ident=item['candidate_id'];op=DATA/'observations'/(ident+'.npz')
  if op.exists():obs=load_observation_bundle(op)
  else:
   front.config=json.loads(Path(item['frontend_config']).read_text());obs=front.extract_video(item['video'])
   obs=dataclasses.replace(obs,clip_id=item['clip_id'],source_group=item['source_group'],metadata={**obs.metadata,'reviewed_internal_training_pilot':True,'projection_review_sha256':item['projection_review_sha256'],'formal_benchmark':False,'time_units':'seconds','image_size_verified':True})
   mask=reliable_mask(obs,ReliabilityConfig(min_confidence=0,allow_diagnostic_visibility=True));assert mask.sum()>30
   assert int(mask.any(-1).sum())>=.85*item['frames'];save_observation_bundle(obs,op)
  row={**item,'observations':str(op),'observations_sha256':sha256_file(op),'training_ready':True,'readiness_level':'reviewed_real_rgb_internal_pilot','observation_protocol':'frozen_detector_video_with_independent_consistency_screen','natural_visibility_verified':False}
  out.append(row);write(DATA/'manifests'/f'qualified_worker_{a.rank}.json',out)
  seed=int(config['seed'])+indices[item['clip_id']];obs=obs.to(device)
  for duration in ([.5] if item['split']=='train' else [0.,.5,1.]):
   settings=copy.deepcopy(config);settings['episode']['deployment_seconds']=duration
   episode=build_from_observations(obs,None,provider,settings,paths,cache,seed,extractor)
   assert not episode.labels;assert not bool((episode.O&episode.H).any())
   feature_frames=int(episode.final_task.context.feature_allowed.sum()) if episode.final_task.context.feature_allowed is not None else 0
   assert feature_frames>0,'RGB features accidentally cleared for all usable frames'
   banks.append({'clip_id':item['clip_id'],'split':item['split'],'seed':seed,'deployment_seconds':duration,'H_points':int(episode.H.sum()),'O_points':int(episode.O.sum()),'V_points':int(episode.V.sum()),'RGB_feature_frames':feature_frames,'support':[x.task.cache_key for x in episode.support],'query':episode.query_task.cache_key,'final':episode.final_task.cache_key,'labels_read':False})
   write(ASSET/'banks'/f'worker_{a.rank}.json',banks);del episode;gc.collect();torch.cuda.empty_cache()
  print(json.dumps({'candidate':ident,'stage':'qualified_and_task_bank_cached','seconds':time.perf_counter()-start,'provider_calls':provider.calls,'proposal_hits':cache.hits,'RGB_hits':extractor.cache_hits,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3}),flush=True)
  del obs;gc.collect();torch.cuda.empty_cache()
 write(DATA/'manifests'/f'qualified_worker_{a.rank}.json',out);write(ASSET/'banks'/f'worker_{a.rank}.json',banks)
 write(ASSET/'worker_status'/f'worker_{a.rank}.json',{'stage':'completed','qualified_clips':len(out),'banks':len(banks),'provider_calls':provider.calls,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3})
if __name__=='__main__':main()
