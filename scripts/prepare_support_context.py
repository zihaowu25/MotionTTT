"""Matched D+S support-context ablation; deployment inputs are reused unchanged."""
from pathlib import Path
import sys,json,dataclasses,argparse,time,traceback
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_recovery
import run_transfer_coverage as coverage
import validate_diffusion_adaptation as d
import prepare_observation_adaptation as prep
from motionttt.workflow import extractor_from_config,cache_from_config,configs_for_episode
from motionttt.paths import ProjectPaths
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank
from motionttt.contracts import Episode,RecoveryTask
from motionttt.observations.raster_occlusion import load_mask,save_mask
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.diffusion_chunks import replay_chunk
from train_sampling_alignment import adapt
OUT=ROOT/'assets/diagnostics/support_context_v3'
def plan():
 coverage.review_gate();cfg=coverage.config();allrows=coverage.rows();parent=json.loads((coverage.OUT/'preparation_plan.json').read_text());keep=set(parent['pool_clips']['motion40']);train={};val={}
 for r in allrows:
  if r['job']['duration']!=1.:continue
  if r['job']['split']=='train' and r['job']['clip_id'] in keep:train.setdefault(r['job']['clip_id'],[]).append(r)
  elif r['job']['split']=='validation':val.setdefault(r['job']['source_group'],[]).append(r)
 clips=sorted(train,key=lambda x:d.hashlib.sha256(x.encode()).hexdigest())[:12];groups=sorted(val,key=lambda x:d.hashlib.sha256(x.encode()).hexdigest())[:12];selected=[r for key in clips for r in train[key]]
 for key in groups:
  cid=min({r['job']['clip_id'] for r in val[key]},key=lambda x:d.hashlib.sha256(x.encode()).hexdigest());selected.extend(r for r in val[key] if r['job']['clip_id']==cid)
 assert len(selected)==48;OUT.mkdir(parents=True,exist_ok=True);d.write(OUT/'plan.json',{'rows':selected,'train_clips':clips,'validation_sources':groups,'selection':'first12 SHA motion40 training clips, first12 SHA validation sources with SHA clip, arm/leg1s each; no outcome selection','intervention':'remove auxiliary torso C only; same D, same S pixels, same observed M targets, same fast initialization/basis/optimizer/sampler/root','final_and_2d_targets_unchanged':True,'labels_used_in_preparation':False,'teacher_used':False,'formal_test_accessed':False,'config':cfg,'parent_review_sha256':d.sha256_file(coverage.OUT/'visual_audit/review.json'),'document_sha256':d.sha256_file(ROOT/'skills/plan/033_20261005_support_context_protocol.md'),'source_files':{str(f.relative_to(ROOT)):d.sha256_file(f) for f in [Path(__file__),ROOT/'scripts/prepare_observation_adaptation.py',ROOT/'scripts/train_sampling_alignment.py']}});print('support context jobs',len(selected),flush=True)
def worker(rank,workers):
 p=json.loads((OUT/'plan.json').read_text());assert all(d.sha256_file(ROOT/f)==h for f,h in p['source_files'].items());paths=ProjectPaths.load();cfg=json.loads(d.CFG.read_text());provider=d.provider();extractor=extractor_from_config(cfg,paths);cache=cache_from_config(paths);adapter=DiffusionAdapter(provider)
 for old in p['rows'][rank::workers]:
  ident=old['job']['id']+'_DS';receipt=OUT/'receipts'/(ident+'.json');receipt.parent.mkdir(parents=True,exist_ok=True)
  if receipt.exists():assert json.loads(receipt.read_text())['status']=='complete';continue
  start=time.time();ep=d.load(old);obs=load_observation_bundle(old['job']['row']['observations']).to('cuda');ctx=ep.final_task.context;deployed=dataclasses.replace(obs,uv=ep.targets.uv,confidence=ep.targets.confidence,reliable_visible=ep.O,features=ctx.features,feature_allowed=ctx.feature_allowed);settings=configs_for_episode(cfg,paths,obs);D=load_mask(old['metadata']['deployment_mask_path']);folder=OUT/'inputs'/ident;folder.mkdir(parents=True,exist_ok=True);zero=np.zeros_like(D);save_mask(folder/'check.npz',zero);supports=[]
  for i,s in enumerate(ep.support):
   S=load_mask(old['metadata']['support'][i]['mask_path']);M=s.target_mask;task=prep.make(deployed,provider,settings,extractor,cache,ep.O&~M,D|S,old['job']['seed']+1000+i);supports.append(RecoveryTask(task,M))
  newep=Episode(supports,ep.final_task,ep.final_task,ep.targets,ep.H,ep.O,torch.zeros_like(ep.V),None).validate();metadata={**old['metadata'],'support_context_protocol':'D+S; M unchanged; V=0; query=final','check_mask_path':str(folder/'check.npz'),'check_mask_file_sha256':d.sha256_file(folder/'check.npz'),'check_interval':None,'parent_bank_sha256':old['sha256'],'contains_labels':False};bank=folder/'episode.pt';save_episode_bank(bank,newep,metadata);job={**old['job'],'id':ident};r={**old,'job':job,'path':str(bank),'sha256':d.sha256_file(bank),'metadata':metadata,'parent':old,'GT_read':False,'teacher_used':False};torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;frozen=coverage.load_cache(old);caches={'final':frozen['final'],**{f'support_{i}':adapter.prepare(s.task,old['job']['seed']+1000+i) for i,s in enumerate(newep.support)}};torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;preds=replay_chunk(adapter,[caches[f'support_{i}'] for i in range(2)],adapter.initial_weight());checks=[]
  for i,s in enumerate(newep.support):
   cc=caches[f'support_{i}'];roots=torch.einsum('n,tnc->tc',cc['root_weights'],cc['baseline_mesh']);extent=float((cc['baseline_mesh']-roots[:,None]).abs().max());assert extent<5 and float(cc['baseline_mesh'].abs().max())<1000,(ident,i,'bad frozen geometry')
   for k in range(3):
    _,depth,legal=d.project_world(preds[i*3+k].centered_mesh+roots[:,None],newep.targets);assert not bool((s.target_mask&~legal).any());checks.append({'support':i,'noise_step':int(cc['trajectory'][k]['t'][0]),'min_target_depth_m':float(depth[s.target_mask].min()),'extent_m':extent})
  W=adapt(adapter,caches,newep,adapter.initial_weight(),p['config'],False);assert torch.isfinite(W).all();dest=OUT/'cache'/(ident+'.pt');dest.parent.mkdir(parents=True,exist_ok=True);torch.save({'contains_labels':False,'bank_sha256':r['sha256'],'caches':d.tree(caches,'cpu')},dest);d.write(dest.with_suffix('.json'),{'sha256':d.sha256_file(dest),'bank_sha256':r['sha256'],'contains_labels':False});r.update(status='complete',seconds=time.time()-start,geometry_checks=checks);d.write(receipt,r);print('prepared',ident,flush=True)
 adapter.close()
def index():
 p=json.loads((OUT/'plan.json').read_text());rows=[json.loads((OUT/'receipts'/(r['job']['id']+'_DS.json')).read_text()) for r in p['rows']];assert len(rows)==48 and all(r['status']=='complete' for r in rows);d.write(OUT/'episode_index.json',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker','index']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();{'plan':plan,'worker':lambda:worker(a.rank,a.workers),'index':index}[a.mode]()
