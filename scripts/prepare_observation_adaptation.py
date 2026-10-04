"""Label-free E0 preparation for fixed train/validation observation diagnostics."""
from pathlib import Path
import argparse,dataclasses,json,sys,time,subprocess
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from motionttt.workflow import provider_from_config,extractor_from_config,cache_from_config,configs_for_episode
from motionttt.paths import ProjectPaths
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.local_episodes import _require_masked_evidence
from motionttt.data.episode_bank import save_episode_bank
from motionttt.contracts import RecoveryTargets,RecoveryTask,Episode,MaskedTask
from motionttt.observations.raster_occlusion import limb_raster,extract_raster,save_mask,MASKER_VERSION
from motionttt.observations.corruption import permitted_context
from motionttt.observations.reliability import reliable_mask,ReliabilityConfig
from motionttt.backbones.proposal_cache import tensor_fingerprint
from motionttt.data.episodes import InsufficientObservations
from motionttt.runtime import sha256_file
OUT=ROOT/'assets/diagnostics/observation_adaptation_v2'
def plan():
 rows=[json.loads(x) for x in (d.DATA/'manifests/clips.jsonl').read_text().splitlines()];old=json.loads((d.OUT/'plan.json').read_text());seen={j['source_group'] for j in old['jobs'] if j['split']=='validation'};jobs=[]
 for split in ('train','validation'):
  groups={}
  for r in rows:
   if r['split']==split and (split=='train' or r['source_group'] in seen):groups.setdefault(r['source_group'],[]).append(r)
  for i,group in enumerate(sorted(groups,key=d.digest)[:8]):
   row=min(groups[group],key=lambda r:d.digest(r['clip_id']));side=int(d.digest(row['clip_id'])[:8],16)%2
   for name,pid in [('leg',4+side),('arm',2+side)]:
    for sec in (.5,1.):jobs.append({'row':row,'split':split,'source_group':group,'clip_id':row['clip_id'],'part':name,'part_id':pid,'duration':sec,'seed':2026100410+len(jobs)*100,'id':row['candidate_id']+'_'+name+str(pid)+f'_D{sec:g}'})
 p={'schema_version':2,'jobs':jobs,'selection':'SHA sources and clips; side from clip SHA; no outcome selection','contains_labels':False,'test_split_accessed':False,'plan_document_sha256':sha256_file(ROOT/'skills/plan/026_20261004_observation_adaptation_experiments.md'),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'manifest_sha256':sha256_file(d.DATA/'manifests/clips.jsonl'),'checkpoint_sha256':sha256_file(d.CKPT),'config_sha256':sha256_file(d.CONFIG),'masker_version':MASKER_VERSION,'teacher_seeds':[4101,4102,4103],'photometric_factors':[.9,1.1],'steps':[3,10],'output_budget_mm':[.1,1.,5.],'teacher_threshold_calibration':'train only, median ensemble deviation and median projection residual','formal_test_accessed':False};d.write(OUT/'preparation_plan.json',p);print({'jobs':len(jobs)})
def make(obs,provider,settings,extractor,cache,allowed,mask,seed):
 fresh=extract_raster(extractor,obs,allowed,mask,seed=seed+10,margin=settings.pixel_margin)
 context=permitted_context(dataclasses.replace(fresh,reliable_visible=allowed),allowed,'rgb_local_occlusion');_require_masked_evidence(context,settings.min_context_points)
 meta={'masker_version':MASKER_VERSION,'mask_sha256':fresh.metadata['raster_mask_sha256'],'extractor':extractor.fingerprint(),'allowed':tensor_fingerprint(allowed)}
 proposal,key=cache.get_or_compute(context,provider,seed=seed,protocol='rgb_local_occlusion',metadata=meta)
 return MaskedTask(proposal,context,key,'rgb_local_occlusion').validate()
def _worker(rank,workers,limit):
 torch.set_num_threads(2);paths=ProjectPaths.load();cfg=json.loads(d.CONFIG.read_text());provider=provider_from_config(cfg,paths,torch.device('cuda'));extractor=extractor_from_config(cfg,paths);cache=cache_from_config(paths);parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda');p=json.loads((OUT/'preparation_plan.json').read_text());assert sha256_file(d.CKPT)==p['checkpoint_sha256'];assert sha256_file(d.CONFIG)==p['config_sha256'];jobs=p['jobs'][rank::workers];jobs=jobs if limit is None else jobs[:limit]
 for job in jobs:
  receipt=OUT/'receipts'/(job['id']+'.json')
  if receipt.exists():continue
  started=time.perf_counter();folder=OUT/'inputs'/job['id'];folder.mkdir(parents=True,exist_ok=True);row=job['row'];assert row['split'] in ('train','validation') and sha256_file(row['observations'])==row['observations_sha256'];obs=load_observation_bundle(row['observations']).to('cuda');settings=configs_for_episode(cfg,paths,obs);seed=job['seed'];requested=obs.frame_valid[:,None].expand_as(obs.confidence).clone();out={'job':job,'GT_read':False}
  try:
   D,_,dp=limb_raster(obs,requested,parts,[job['part_id']],job['duration'],seed+1)
   deployed=extract_raster(extractor,obs,requested,D,seed=seed+10,margin=settings.pixel_margin);O=reliable_mask(deployed,ReliabilityConfig(settings.min_confidence,settings.max_speed_pixels_per_second,settings.allow_diagnostic_visibility));deployed=dataclasses.replace(deployed,reliable_visible=O,rgb_paths=obs.rgb_paths);targets=RecoveryTargets.from_observations(deployed);H=~O
   C,V,vp=limb_raster(deployed,O,parts,[1],.25,seed+2);A=O&~V
   query=make(deployed,provider,settings,extractor,cache,A,D|C,seed+2000);final=make(deployed,provider,settings,extractor,cache,O,D,seed+3000);support=[];sp=[]
   for i,sec in enumerate((.5,1.)):
    S,M,interval=limb_raster(deployed,A,parts,[job['part_id']],sec,seed+100+i*997);task=make(deployed,provider,settings,extractor,cache,A&~M,D|C|S,seed+1000+i);support.append(RecoveryTask(task,M));path=folder/f'support_{i}.npz';save_mask(path,S);sp.append({'mask_path':str(path),'mask_file_sha256':sha256_file(path),'interval':interval})
   for name,mask in [('deployment',D),('check',C)]:save_mask(folder/(name+'.npz'),mask)
   metadata={'clip_id':obs.clip_id,'observations_sha256':row['observations_sha256'],'config_sha256':p['config_sha256'],'contains_labels':False,'masker_version':MASKER_VERSION,'deployment_interval':dp,'check_interval':vp,'support':sp,'deployment_mask_path':str(folder/'deployment.npz'),'check_mask_path':str(folder/'check.npz'),'deployment_mask_file_sha256':sha256_file(folder/'deployment.npz'),'check_mask_file_sha256':sha256_file(folder/'check.npz'),'provider':provider.fingerprint(),'extractor':extractor.fingerprint()};metadata=json.loads(json.dumps(metadata,sort_keys=True,allow_nan=False));ep=Episode(support,query,final,targets,H,O,V,None).validate();dest=folder/'episode.pt';save_episode_bank(dest,ep,metadata)
   # Teacher sees D+V, never original D or independent V pixels. Same frame/calibration.
   teacher=[]
   for ts in p['teacher_seeds']:
    proposal,_=cache.get_or_compute(query.context,provider,seed=ts,protocol='rgb_local_occlusion',metadata={'teacher':True,'query_mask_sha256':metadata['deployment_mask_file_sha256'],'check_sha256':metadata['check_mask_file_sha256']});teacher.append(proposal.centered_mesh.cpu().numpy())
   for factor in p['photometric_factors']:
    fresh=extract_raster(extractor,deployed,A,D|C,seed=seed+2010,margin=settings.pixel_margin,photometric=factor);ctx=permitted_context(dataclasses.replace(fresh,reliable_visible=A),A,'rgb_local_occlusion');_require_masked_evidence(ctx,settings.min_context_points);proposal,_=cache.get_or_compute(ctx,provider,seed=p['teacher_seeds'][0],protocol='rgb_local_occlusion',metadata={'teacher':True,'photometric':factor,'D':metadata['deployment_mask_file_sha256'],'V':metadata['check_mask_file_sha256']});teacher.append(proposal.centered_mesh.cpu().numpy())
   tp=folder/'teacher.npz';np.savez_compressed(tp,centered_mesh=np.stack(teacher));out.update(status='complete',path=str(dest),sha256=sha256_file(dest),metadata=metadata,teacher_path=str(tp),teacher_sha256=sha256_file(tp))
  except (InsufficientObservations,) as exc:out.update(status='unavailable',reason=str(exc))
  out['seconds']=time.perf_counter()-started;out['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/2**30;d.write(receipt,out);print(json.dumps({'id':job['id'],'status':out['status'],'seconds':out['seconds']}),flush=True)
 d.write(OUT/f'preparation_worker_{rank}_status.json',{'completed':True,'jobs':len(jobs),'GT_read':False})
def worker(rank,workers,limit):
 import fcntl
 lock=OUT/f"preparation_rank_{rank}.lock";lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open("a+") as handle:
  fcntl.flock(handle,fcntl.LOCK_EX)
  jobs=json.loads((OUT/"preparation_plan.json").read_text())["jobs"][rank::workers]
  jobs=jobs if limit is None else jobs[:limit]
  if all((OUT/"receipts"/(j["id"]+".json")).exists() for j in jobs):return
  _worker(rank,workers,limit)
def index():
 p=json.loads((OUT/'preparation_plan.json').read_text());receipts=[json.loads((OUT/'receipts'/(j['id']+'.json')).read_text()) for j in p['jobs']];d.write(OUT/'episode_index.json',[r for r in receipts if r['status']=='complete']);d.write(OUT/'preparation_summary.json',{'requested':len(p['jobs']),'complete':sum(r['status']=='complete' for r in receipts),'unavailable':[r for r in receipts if r['status']!='complete'],'GT_read':False});print({'complete':sum(r['status']=='complete' for r in receipts)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker','index']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);a=p.parse_args();{'plan':plan,'index':index,'worker':lambda:worker(a.rank,a.workers,a.limit)}[a.mode]()
