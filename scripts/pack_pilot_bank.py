"""Pack only verified hot-cache episodes; never run a surrogate backbone."""
from pathlib import Path
import sys,argparse,json,copy,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.paths import ProjectPaths
from motionttt.workflow import read_experiment,cache_from_config,extractor_from_config,build_from_observations
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank,load_episode_bank
from motionttt.data.manifests import sha256_file
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_training_pilot_v1');ASSET=ROOT/'assets/preparation/training_pilot_v1'
class VerifiedCachedProvider:
 def __init__(self,fingerprint):
  self.value=fingerprint
  for item in fingerprint['resources'].values():
   if sha256_file(item['path'])!=item['sha256']:raise ValueError('Frozen resource changed')
 def fingerprint(self):return self.value
 def reconstruct(self,*args,**kwargs):raise RuntimeError('Packing requires an existing genuine frozen proposal; no surrogate or recompute allowed')
def main():
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(2)
 config=read_experiment(ROOT/'configs/experiments/training_pilot_v1.json',ProjectPaths.load());banks=[]
 for f in sorted((ASSET/'banks').glob('worker_*.json')):banks.extend(json.loads(f.read_text()))
 rows=json.loads((DATA/'manifests/input_clips.json').read_text());lookup={x['clip_id']:x for x in rows};cache=cache_from_config(ProjectPaths.load())
 first=json.loads((cache.root/(banks[0]['final']+'.json')).read_text());provider=VerifiedCachedProvider(first['fingerprint']['provider'])
 policy=first['fingerprint']['metadata']['extractor']['plugin_configuration']['numerical_policy']
 torch.set_float32_matmul_precision(policy['float32_matmul_precision']);torch.backends.cuda.matmul.allow_tf32=policy['cuda_matmul_allow_tf32'];torch.backends.cudnn.allow_tf32=policy['cudnn_allow_tf32'];torch.backends.cudnn.deterministic=policy['cudnn_deterministic'];torch.backends.cudnn.benchmark=policy['cudnn_benchmark'];torch.use_deterministic_algorithms(policy['deterministic_algorithms'])
 extractor=extractor_from_config(config,ProjectPaths.load());packed=[]
 for bank in banks[a.rank::a.workers]:
  item=lookup[bank['clip_id']];obs=load_observation_bundle(DATA/'observations'/(item['candidate_id']+'.npz'));settings=copy.deepcopy(config);settings['episode']['deployment_seconds']=bank['deployment_seconds']
  episode=build_from_observations(obs,None,provider,settings,ProjectPaths.load(),cache,bank['seed'],extractor)
  assert episode.final_task.cache_key==bank['final'] and episode.query_task.cache_key==bank['query']
  assert [x.task.cache_key for x in episode.support]==bank['support'];assert extractor.plugin_calls==0
  metadata={'clip_id':item['clip_id'],'candidate_id':item['candidate_id'],'observations_sha256':sha256_file(DATA/'observations'/(item['candidate_id']+'.npz')),'episode_config':settings['episode'],'seed':bank['seed'],'source_bank':bank,'provider':provider.fingerprint(),'extractor':extractor.fingerprint()}
  path=ROOT/'assets/cache/episodes/training_pilot_v1'/f"{item['candidate_id']}_H{bank['deployment_seconds']:g}.pt";save_episode_bank(path,episode,metadata)
  restored,_=load_episode_bank(path);torch.testing.assert_close(episode.targets.uv,restored.targets.uv,atol=0,rtol=0)
  packed.append({**bank,'path':str(path),'sha256':sha256_file(path),'metadata':metadata});(ASSET/f'packed_bank_{a.rank}.json').write_text(json.dumps(packed,indent=2)+'\n')
  print(json.dumps({'clip':item['candidate_id'],'H':bank['deployment_seconds'],'packed':True,'genuine_hot_proposals':True}),flush=True)
if __name__=='__main__':main()
