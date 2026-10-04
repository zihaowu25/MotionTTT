"""Controlled part-following RGB erasure; every proposal rebuilt, no label access."""
from pathlib import Path
import argparse,copy,dataclasses,json,sys,time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from motionttt.workflow import provider_from_config,extractor_from_config,cache_from_config,configs_for_episode
from motionttt.paths import ProjectPaths
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.local_episodes import _make_local_task
from motionttt.data.episode_bank import save_episode_bank
from motionttt.contracts import RecoveryTargets,RecoveryTask,Episode
from motionttt.observations.pixel_occlusion import extract_local,points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
from motionttt.observations.reliability import reliable_mask,ReliabilityConfig
from motionttt.data.episodes import InsufficientObservations
from motionttt.runtime import sha256_file
OUT=ROOT/'assets/diagnostics/recovery_bottleneck_v1/controlled'
GROUPS={'legs':(4,5),'arms':(2,3),'torso':(1,)}
def sample(obs,available,parts,name,seconds,seed):
 group=torch.zeros_like(parts,dtype=torch.bool)
 for i in GROUPS[name]:group|=parts==i
 times=obs.timestamps;dt=float((times[1:]-times[:-1]).median());n=int(round(seconds/dt));starts=torch.randperm(max(1,len(times)-n+1),generator=torch.Generator().manual_seed(seed)).tolist()
 for first in starts:
  end=first+n
  if end>len(times) or not bool(obs.frame_valid[first:end].all()):continue
  rectangles=[];covered=0
  for t in range(first,end):
   fixed=available[t]&group&(obs.confidence[t]>0)&torch.isfinite(obs.uv[t]).all(-1)
   if int(fixed.sum())<4:continue
   q=obs.uv[t,fixed];wh=obs.image_size[t];lo=((q.min(0).values-6)/wh).clamp(0,1);hi=((q.max(0).values+6)/wh).clamp(0,1)
   if bool((hi-lo<=0).any()):continue
   rectangles.append(FixedImageRectangle(tuple(float(x) for x in torch.cat([lo,hi])),t,t+1));covered+=1
  if covered<.8*n:continue
  mask=available&points_in_rectangles(obs.uv,obs.image_size,rectangles);anchors=(available&~mask).sum(-1)>=3;mask&=anchors[:,None]
  if int(mask.sum())<64 or int((available&~mask).sum())<4:continue
  return rectangles,mask,{'first_frame':first,'stop_frame':end,'requested_seconds':seconds,'raster_frames':covered,'available_target_points':int(mask.sum()),'target_group':name}
 raise InsufficientObservations('No contiguous reliable interval for '+name+' at '+str(seconds)+' seconds')
def plan():
 base=json.loads((d.OUT/'plan.json').read_text());val=[];seen=set()
 for j in base['jobs']:
  if j['split']=='validation' and j['clip_id'] not in seen:val.append(j);seen.add(j['clip_id'])
 jobs=[]
 for i,j in enumerate(val[:8]):
  variants=[('legs',1.)]
  if i<4:variants.append(('arms',1.))
  else:variants.append(('legs',.5))
  for name,seconds in variants:jobs.append({'row':j['row'],'source_group':j['source_group'],'clip_id':j['clip_id'],'part':name,'duration':seconds,'seed':2026100400+i*100,'id':j['candidate_id']+'_'+name+f'_D{seconds:g}'})
 p={'schema_version':1,'diagnostic_only':True,'test_split_accessed':False,'deployment_masks_from_clean_2d_only_for_controlled_experiment_creation':True,'support_masks_from_deployment_observations_only':True,'GT_read_by_preparation':False,'source_plan_sha256':sha256_file(d.OUT/'plan.json'),'checkpoint_sha256':base['checkpoint_sha256'],'jobs':jobs,'support_count_per_variant':2,'variants':['part_duration_matched','part_matched_duration_mismatch','part_mismatch_duration_matched','both_mismatched']};d.write(OUT/'preparation_plan.json',p);print({'jobs':len(jobs),'clips':len(val[:8])})
def worker(rank,workers):
 torch.set_num_threads(2);torch.cuda.set_device(0);paths=ProjectPaths.load();cfg=json.loads(d.CONFIG.read_text());provider=provider_from_config(cfg,paths,torch.device('cuda'));extractor=extractor_from_config(cfg,paths);cache=cache_from_config(paths);parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda');p=json.loads((OUT/'preparation_plan.json').read_text());results=[]
 for job in p['jobs'][rank::workers]:
  start=time.perf_counter();folder=OUT/'receipts';receipt=folder/(job['id']+'.json')
  if receipt.exists():continue
  row=job['row'];obs=load_observation_bundle(row['observations']).to('cuda');assert sha256_file(row['observations'])==row['observations_sha256'];settings=configs_for_episode(cfg,paths,obs);seed=job['seed'];requested=obs.frame_valid[:,None].expand_as(obs.confidence).clone();settings=dataclasses.replace(settings,support_count=2);out={'job':job,'status':'complete','variants':[],'GT_read':False}
  try:
   deployment,unused,dp=sample(obs,requested,parts,job['part'],job['duration'],seed+1)
   deployed=extract_local(extractor,obs,requested,deployment,seed=seed+10,margin=settings.pixel_margin);O=reliable_mask(deployed,ReliabilityConfig(settings.min_confidence,settings.max_speed_pixels_per_second,settings.allow_diagnostic_visibility));deployed=dataclasses.replace(deployed,reliable_visible=O,rgb_paths=obs.rgb_paths);targets=RecoveryTargets.from_observations(deployed);H=~O
   vr,V,vp=sample(deployed,O,parts,'torso',.25,seed+2);A=O&~V
   query,qp=_make_local_task(deployed,provider,settings,extractor,cache,H,O,V,A,deployment+vr,seed+2000)
   final,fp=_make_local_task(deployed,provider,settings,extractor,cache,H,O,V,O,deployment,seed+3000)
   for mode in p['variants']:
    dest=OUT/'banks'/(job['id']+'_'+mode+'.pt');desiredpart=job['part'] if mode in ('part_duration_matched','part_matched_duration_mismatch') else ('arms' if job['part']=='legs' else 'legs');duration=job['duration'] if mode in ('part_duration_matched','part_mismatch_duration_matched') else (.5 if job['duration']==1 else 1.)
    support=[];sp=[];intervals=[]
    try:
     for i in range(2):
      rects,M,interval=sample(deployed,A,parts,desiredpart,duration,seed+100+i*997);task,tt=_make_local_task(deployed,provider,settings,extractor,cache,H,O,V,A&~M,deployment+vr+rects,seed+1000+i);support.append(RecoveryTask(task,M));sp.append(tt);intervals.append(interval)
     ep=Episode(support,query,final,targets,H,O,V,None).validate();pixel_plan={'deployment_rectangles':[r.__dict__ for r in deployment],'check_rectangles':[r.__dict__ for r in vr],'tasks':sp+[qp,fp],'deployment_interval':dp,'support_intervals':intervals,'pixel_erasure_verified':True,'natural_visibility_verified':False,'contains_labels':False};metadata={'clip_id':obs.clip_id,'candidate_id':row['candidate_id'],'observations_sha256':row['observations_sha256'],'pixel_plan':pixel_plan,'support_mode':mode,'part':job['part'],'duration':job['duration'],'config_sha256':sha256_file(d.CONFIG),'provider':provider.fingerprint(),'extractor':extractor.fingerprint(),'contains_labels':False};metadata=json.loads(json.dumps(metadata,sort_keys=True,allow_nan=False));save_episode_bank(dest,ep,metadata);out['variants'].append({'status':'complete','task_id':job['id']+'_'+mode,'path':str(dest),'sha256':sha256_file(dest),'metadata':metadata,'split':'validation','band':job['part'],'clip_id':obs.clip_id,'source_group':job['source_group'],'row':row,'support_mode':mode,'condition_id':job['id'],'deployment_seconds':job['duration'],'candidate_id':row['candidate_id']})
    except InsufficientObservations as exc:out['variants'].append({'support_mode':mode,'status':'unavailable','reason':str(exc)})
   out['deployment_interval']=dp;out['seconds']=time.perf_counter()-start
  except InsufficientObservations as exc:out['status']='unavailable';out['reason']=str(exc)
  d.write(receipt,out);print(json.dumps({'condition':job['id'],'status':out['status'],'variants':len(out['variants']),'seconds':time.perf_counter()-start}),flush=True)
 d.write(OUT/f'worker_{rank}_status.json',{'completed':True,'GT_read':False})
def index():
 p=json.loads((OUT/'preparation_plan.json').read_text());receipts=[json.loads((OUT/'receipts'/(j['id']+'.json')).read_text()) for j in p['jobs']];complete=[v for r in receipts for v in r['variants'] if v['status']=='complete'];base=json.loads((d.OUT/'plan.json').read_text());base['jobs']=complete;base['source_plan_sha256']=sha256_file(d.OUT/'plan.json');d.write(OUT/'plan.json',base);d.write(OUT/'preparation_summary.json',{'conditions':len(receipts),'complete_banks':len(complete),'unavailable_conditions':[{'condition':r['job']['id'],'reason':r.get('reason')} for r in receipts if r['status']!='complete'],'unavailable_variants':[{'condition':r['job']['id'],**v} for r in receipts for v in r['variants'] if v['status']!='complete'],'test_split_accessed':False,'GT_read':False});print({'complete_banks':len(complete)})
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('mode',choices=['plan','worker','index']);q.add_argument('--rank',type=int,default=0);q.add_argument('--workers',type=int,default=8);a=q.parse_args();{'plan':plan,'index':index,'worker':lambda:worker(a.rank,a.workers)}[a.mode]()
