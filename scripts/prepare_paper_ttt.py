"""Build new D+S banks, keeping 3D supervision in a separate offline manifest."""
from pathlib import Path
import sys,argparse,json,hashlib,dataclasses,time,fcntl,subprocess
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config,extractor_from_config,cache_from_config,configs_for_episode
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank,load_episode_bank
from motionttt.data.episodes import InsufficientObservations
from motionttt.data.local_episodes import _require_masked_evidence
from motionttt.contracts import RecoveryTask,RecoveryTargets,Episode,MaskedTask
from motionttt.observations.raster_occlusion import limb_raster,extract_raster,save_mask,MASKER_VERSION
from motionttt.observations.reliability import reliable_mask,ReliabilityConfig
from motionttt.observations.corruption import permitted_context
from motionttt.backbones.proposal_cache import tensor_fingerprint
from motionttt.ttt.support import missing_limb_and_duration
OUT=ROOT/'assets/runs/paper_ttt_v2'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared')

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(path)

def tree(value,device):
 if isinstance(value,torch.Tensor):return value.detach().to(device)
 if isinstance(value,dict):return {k:tree(v,device) for k,v in value.items()}
 if isinstance(value,list):return [tree(v,device) for v in value]
 return value

def plan():
 if (OUT/'preparation_plan.json').exists():raise FileExistsError('Existing immutable plan')
 cfg=json.loads((ROOT/'assets/runs/formal_recovery_v1/configs/meta.json').read_text())
 cfg['episode']['support_count']=2;cfg['episode']['check_seconds']=0.;cfg['episode']['support_seconds']=[.5,1.]
 for key in ['model','recovery_loss','supervision','training','adaptation']:cfg.pop(key,None)
 write(OUT/'frontend_provider_config.json',cfg)
 manifest=DATA/'motionttt_formal_v1/manifests/clips.jsonl'
 rows=[json.loads(x) for x in manifest.read_text().splitlines()]
 rows=[r for r in rows if r['split'] in ('train','validation')]
 conf=DATA/'motionttt_confirmation_v2/manifests/clips.jsonl'
 rows += [dict(json.loads(x),split='development_confirmation') for x in conf.read_text().splitlines()]
 for dataset,asset in [('motionttt_formal_v1','formal_v1'),('motionttt_confirmation_v2','confirmation_v2')]:
  review=json.loads((ROOT/'assets/preparation'/asset/'visual_audit/review.json').read_text())
  assert review.get('actual_image_inspection') or review.get('actual_image_review') or review.get('actual_image_inspection_completed')
  if 'manifest_sha256' in review:assert review['manifest_sha256']==sha256_file(DATA/dataset/'manifests/clips.jsonl')
  else:assert all(r.get('visual_review_sha256')==sha256_file(ROOT/'assets/preparation'/asset/'visual_audit/review.json') for r in rows if r['split']!='development_confirmation')
 jobs=[];labels={}
 for row in sorted(rows,key=lambda r:hashlib.sha256(r['clip_id'].encode()).hexdigest()):
  assert row['projection_review_verified']
  rowid=row['candidate_id'];labels[rowid]={k:row[k] for k in ('labels','labels_sha256','observations','observations_sha256','source_motion_id','motion_sha256','person_group_id','recording_id','source_group','split')}
  public={k:row[k] for k in ('candidate_id','clip_id','split','source_group','observations','observations_sha256','frontend_config','frontend_config_sha256','source_motion_id','source_rendering_batch','camera_group_id','person_group_id','recording_id')}
  side=int(hashlib.sha256(row['clip_id'].encode()).hexdigest()[:8],16)%2
  for part,pid in [('arm',2+side),('leg',4+side)]:
   jobs.append({'id':rowid+'_'+part+str(pid)+'_D1','row':public,'split':row['split'],'source_group':row['source_group'],'part':part,'part_id':pid,'duration':1.,'seed':202610050000+len(jobs)*100})
 write(OUT/'offline_labels.json',labels)
 sources={str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'motionttt/ttt').glob('*.py'))+list((ROOT/'scripts').glob('*paper_ttt*.py'))}
 write(OUT/'preparation_plan.json',{'schema_version':2,'jobs':jobs,'labels_read_by_preparation':False,'config_sha256':sha256_file(OUT/'frontend_provider_config.json'),'document_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in [ROOT/'skills/051_20261005_paper_method_design.md',ROOT/'skills/plan/052_20261005_paper_experiment_protocol.md']},'source_files':sources,'manifest_sha256':sha256_file(manifest),'confirmation_manifest_sha256':sha256_file(conf),'protocol':'D+S; no C; observed missing limb and duration; fallback included','train_clips':sum(r['split']=='train' for r in rows),'masker_version':MASKER_VERSION,'natural_visibility_verified':False,'known_camera_only':True,'formal_sealed_test_included':False})
 print('planned',len(jobs),'conditions',flush=True)

def gate():
 p=json.loads((OUT/'preparation_plan.json').read_text());assert p['config_sha256']==sha256_file(OUT/'frontend_provider_config.json')
 assert all(sha256_file(ROOT/k)==v for k,v in p['source_files'].items()),'Source binding changed'
 return p

def task(obs,provider,extractor,cache,allowed,mask,seed,settings):
 try:fresh=extract_raster(extractor,obs,allowed,mask,seed=seed+10,margin=settings.pixel_margin)
 except ValueError as exc:
  if str(exc) not in ('No permitted real RGB frame is available for extraction','No permitted person was detected; dense correspondences cannot be fabricated'):raise
  raise InsufficientObservations(str(exc)) from exc
 context=permitted_context(dataclasses.replace(fresh,reliable_visible=allowed),allowed,'rgb_local_occlusion');_require_masked_evidence(context,settings.min_context_points)
 proposal,key=cache.get_or_compute(context,provider,seed=seed,protocol='rgb_local_occlusion',metadata={'masker':MASKER_VERSION,'mask_sha256':fresh.metadata['raster_mask_sha256'],'allowed':tensor_fingerprint(allowed),'extractor':extractor.fingerprint()})
 return MaskedTask(proposal,context,key,'rgb_local_occlusion').validate()

def worker(rank,workers,limit=None,ids=None):
 p=gate();torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);paths=ProjectPaths.load();cfg=json.loads((OUT/'frontend_provider_config.json').read_text());provider=provider_from_config(cfg,paths,torch.device('cuda'));extractor=extractor_from_config(cfg,paths);proposal_cache=cache_from_config(paths);adapter=DiffusionAdapter(provider)
 parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda')
 jobs=p['jobs']
 if ids:jobs=[j for j in jobs if j['id'] in ids]
 jobs=jobs[rank::workers]
 if limit:jobs=jobs[:limit]
 for job in jobs:
  folder=OUT/'inputs'/job['id'];folder.mkdir(parents=True,exist_ok=True);receipt=folder/'receipt.json'
  with (folder/'preparation.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if receipt.exists():continue
   started=time.perf_counter();D=None;deployment=None;row=job['row'];assert sha256_file(row['observations'])==row['observations_sha256']
   obs=load_observation_bundle(row['observations']).to('cuda');settings=configs_for_episode(cfg,paths,obs);seed=job['seed'];requested=obs.frame_valid[:,None].expand_as(obs.confidence).clone()
   # The per-row source has identical frozen frontend model resources. Calibration
   # and frames are supplied explicitly by each masked extraction callback.
   try:
    D,_,deployment=limb_raster(obs,requested,parts,[job['part_id']],job['duration'],seed+1)
    save_mask(folder/'deployment.npz',D)
    deployed=extract_raster(extractor,obs,requested,D,seed=seed+10,margin=settings.pixel_margin)
    O=reliable_mask(deployed,ReliabilityConfig(settings.min_confidence,settings.max_speed_pixels_per_second,settings.allow_diagnostic_visibility))
    deployed=dataclasses.replace(deployed,reliable_visible=O,rgb_paths=obs.rgb_paths)
    targets=RecoveryTargets.from_observations(deployed)
    final=task(deployed,provider,extractor,proposal_cache,O,D,seed+3000,settings)
    supports=[];support_info=[];fallback=None
    pid,durations,selection=missing_limb_and_duration(deployed,O,parts)
    try:
     for i,seconds in enumerate(durations):
      S,M,interval=limb_raster(deployed,O,parts,[pid],seconds,seed+100+i*997)
      support_task=task(deployed,provider,extractor,proposal_cache,O&~M,D|S,seed+1000+i,settings)
      supports.append(RecoveryTask(support_task,M));save_mask(folder/f'support_{i}.npz',S)
      support_info.append({'duration':seconds,'interval':interval,'mask_path':str(folder/f'support_{i}.npz'),'sha256':sha256_file(folder/f'support_{i}.npz')})
    except InsufficientObservations as exc:
     supports=[];fallback=str(exc)
    save_mask(folder/'deployment.npz',D)
    episode=Episode(supports,final,final,targets,~O,O,torch.zeros_like(O),None).validate()
    metadata={'contains_labels':False,'job_id':job['id'],'selection':selection,'deployment':deployment,'support':support_info,'fallback_reason':fallback,'plan_sha256':sha256_file(OUT/'preparation_plan.json'),'deployment_mask_sha256':sha256_file(folder/'deployment.npz')}
    save_episode_bank(folder/'episode.pt',episode,metadata)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    caches={}
    for name,t,sd in [('final',final,seed+3000)]+[(f'support_{i}',s.task,seed+1000+i) for i,s in enumerate(supports)]:
     caches[name]=adapter.prepare(t,sd)
     error=float((caches[name]['baseline_mesh']-t.proposal.mesh_world()).abs().max())
     if error>=1e-5:raise RuntimeError(f'Cache differs from same-input frozen proposal: {error}')
    torch.save({'contains_labels':False,'bank_sha256':sha256_file(folder/'episode.pt'),'caches':tree(caches,'cpu')},folder/'cache.pt')
    out={'job':job,'status':'ready' if not fallback else 'fallback','bank':str(folder/'episode.pt'),'bank_sha256':sha256_file(folder/'episode.pt'),'cache':str(folder/'cache.pt'),'cache_sha256':sha256_file(folder/'cache.pt'),'metadata':metadata,'seconds':time.perf_counter()-started,'labels_read':False}
    write(receipt,out);print('prepared',job['id'],out['status'],round(out['seconds'],2),flush=True)
   except (InsufficientObservations,ValueError) as exc:
    if not isinstance(exc,InsufficientObservations) and str(exc) not in ('No permitted real RGB frame is available for extraction','No permitted person was detected; dense correspondences cannot be fabricated'):raise
    # Retain this input in every denominator and training presentation order.
    # No motion or reliable observation can be claimed when the frontend has none.
    write(receipt,{'job':job,'status':'input_failure','declared_missing_evidence':True,'reason':str(exc),'deployment':deployment,'deployment_mask_path':str(folder/'deployment.npz') if D is not None else None,'seconds':time.perf_counter()-started,'labels_read':False});print('input_failure',job['id'],str(exc),flush=True)
 adapter.close()

def index():
 p=gate();receipts=[json.loads((OUT/'inputs'/j['id']/'receipt.json').read_text()) for j in p['jobs'] if (OUT/'inputs'/j['id']/'receipt.json').exists()]
 write(OUT/'episode_index.json',receipts);write(OUT/'preparation_status.json',{'requested':len(p['jobs']),'completed':len(receipts),'ready':sum(r['status']=='ready' for r in receipts),'fallback':sum(r['status']=='fallback' for r in receipts),'input_failures':[r for r in receipts if r['status']=='input_failure']});print('indexed',len(receipts),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker','index']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);a=p.parse_args()
 {'plan':plan,'index':index,'worker':lambda:worker(a.rank,a.workers,a.limit)}[a.mode]()
