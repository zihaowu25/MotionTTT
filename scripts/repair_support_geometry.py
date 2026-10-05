"""Label-free deterministic repair of a numerically invalid auxiliary support input.

Deployment input and labels remain untouched. Failures and old banks are retained.
"""
from pathlib import Path
import sys,json,dataclasses,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_coverage as old
import validate_diffusion_adaptation as d
import prepare_observation_adaptation as prep
from motionttt.workflow import extractor_from_config,cache_from_config,configs_for_episode
from motionttt.paths import ProjectPaths
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank
from motionttt.contracts import Episode,RecoveryTask
from motionttt.observations.raster_occlusion import limb_raster,load_mask,save_mask,points_in_raster
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.diffusion_chunks import replay_chunk
OUT=ROOT/'assets/diagnostics/diffusion_transfer_recovery_v2'
def run():
 OUT.mkdir(parents=True,exist_ok=True);depth=json.loads((old.OUT/'depth_audit.json').read_text());invalid={r['condition_id'] for r in depth if any(s['bad_points'] for s in r['states'])};assert len(invalid)==1,invalid
 row=next(r for r in old.rows() if r['job']['id'] in invalid);ep=d.load(row);obs=load_observation_bundle(row['job']['row']['observations']).to('cuda');ctx=ep.final_task.context
 deployed=dataclasses.replace(obs,uv=ep.targets.uv,confidence=ep.targets.confidence,reliable_visible=ep.O,features=ctx.features,feature_allowed=ctx.feature_allowed)
 paths=ProjectPaths.load();cfg=json.loads(d.CFG.read_text());provider=d.provider();extractor=extractor_from_config(cfg,paths);cache=cache_from_config(paths);settings=configs_for_episode(cfg,paths,obs);adapter=DiffusionAdapter(provider);parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda');D=load_mask(row['metadata']['deployment_mask_path']);attempts=[];seed=row['job']['seed'];repair=None
 for attempt in range(1,5):
  C,V,interval=limb_raster(deployed,ep.O,parts,[1],.25,seed+2+10000*attempt);A=ep.O&~V;folder=OUT/'inputs'/row['job']['id']/f'attempt_{attempt}';folder.mkdir(parents=True,exist_ok=True);save_mask(folder/'check.npz',C)
  query=prep.make(deployed,provider,settings,extractor,cache,A,D|C,seed+2000);supports=[];meta_support=[]
  for i,s in enumerate(ep.support):
   S=load_mask(row['metadata']['support'][i]['mask_path']);M=A&points_in_raster(deployed.uv,S);task=prep.make(deployed,provider,settings,extractor,cache,A&~M,D|C|S,seed+1000+i);supports.append(RecoveryTask(task,M));meta_support.append({**row['metadata']['support'][i],'repair_target_count':int(M.sum())})
  newep=Episode(supports,query,ep.final_task,ep.targets,ep.H,ep.O,V,None).validate();torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
  caches={name:adapter.prepare(task,ts) for name,task,ts in [('final',newep.final_task,seed+3000)]+[(f'support_{i}',s.task,seed+1000+i) for i,s in enumerate(newep.support)]}
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;preds=replay_chunk(adapter,[caches[f'support_{i}'] for i in range(2)],adapter.initial_weight());stats=[]
  for i,s in enumerate(newep.support):
   cc=caches[f'support_{i}'];roots=torch.einsum('n,tnc->tc',cc['root_weights'],cc['baseline_mesh']);extent=float((cc['baseline_mesh']-roots[:,None]).abs().max())
   for k in range(3):
    uv,depth,legal=d.project_world(preds[i*3+k].centered_mesh+roots[:,None],newep.targets);M=s.target_mask;stats.append({'support':i,'noise_step':int(cc['trajectory'][k]['t'][0]),'bad_points':int((M&~legal).sum()),'body_extent_m':extent,'world_abs_max_m':float(cc['baseline_mesh'].abs().max()),'min_target_depth_m':float(depth[M].min())})
  good=all(s['bad_points']==0 and s['body_extent_m']<5 and s['world_abs_max_m']<1000 for s in stats);attempts.append({'attempt':attempt,'check_interval':interval,'quality':stats,'passed':good});d.write(OUT/'repair_attempts.json',{'GT_read':False,'selection':'first deterministic C retry whose all support targets project legally and frozen geometry is bounded; no error/GT metric selection','attempts':attempts})
  if not good:continue
  metadata={**row['metadata'],'check_interval':interval,'check_mask_path':str(folder/'check.npz'),'check_mask_file_sha256':d.sha256_file(folder/'check.npz'),'support':meta_support,'numerical_repair':{'original_bank_sha256':row['sha256'],'attempt':attempt,'deployment_input_unchanged':True,'targets_and_labels_unchanged':True,'source_script_sha256':d.sha256_file(__file__)}}
  bank=folder/'episode.pt';save_episode_bank(bank,newep,metadata);newrow={**row,'path':str(bank),'sha256':d.sha256_file(bank),'metadata':metadata,'teacher_scope':'historical D+C teacher retained for contract only and never used by coverage experiments'}
  dest=OUT/'cache'/(row['job']['id']+'.pt');dest.parent.mkdir(parents=True,exist_ok=True);torch.save({'contains_labels':False,'bank_sha256':newrow['sha256'],'caches':d.tree(caches,'cpu')},dest);d.write(dest.with_suffix('.json'),{'sha256':d.sha256_file(dest),'contains_labels':False,'bank_sha256':newrow['sha256']});d.write(OUT/'repaired_row.json',newrow);repair=newrow;break
 adapter.close();assert repair is not None,'No valid support repair; retain failed inputs'
 print('repaired',row['job']['id'],'attempt',attempt,flush=True)
if __name__=='__main__':run()
