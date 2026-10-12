"""Project research dataset built from independently screened RGB sources.

Modes expose stage readiness explicitly; official benchmark readiness is separate.
Holdouts are frozen before feature extraction and any training.
"""
from pathlib import Path
import argparse,copy,dataclasses,hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np,torch
import prepare_training_pilot as pipeline
from motionttt.paths import ProjectPaths
from motionttt.data.manifests import GROUP_KEYS,sha256_file,write_jsonl,read_jsonl,verify_disjoint_sources,connected_source_groups
from motionttt.data.clip_dataset import save_observation_bundle,load_observation_bundle
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM')
OUT=DATA/'prepared/motionttt_formal_v1';ASSET=ROOT/'assets/preparation/formal_v1';CFG=ROOT/'configs/data/bedlam_formal.json'
def js(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def index(args):
 source=read_jsonl(DATA/'versions/formal_v1/manifests/sequences.jsonl');groups={}
 for row in source:
  if row['frames']>=110:groups.setdefault(row['source_rendering_batch'],[]).append(row)
 selected=[]
 for batch,rows in sorted(groups.items()):
  rows.sort(key=lambda r:hashlib.sha256(('20261004/'+r['sequence']).encode()).hexdigest());selected.extend(rows[:args.scenes_per_batch])
 manifest=DATA/'versions/formal_v1/manifests/selected_sequences.jsonl';write_jsonl(manifest,selected,overwrite=True)
 cfg=json.loads((ROOT/'configs/data/bedlam_pilot.json').read_text());cfg.update(source_manifest=str(manifest.relative_to(DATA.parent)),output_dir=str(OUT.relative_to(DATA.parent)),max_source_records=0,sequences=[],split_fractions={'train':.7,'validation':.15,'test':.15});js(CFG,cfg)
 js(ASSET/'scope.json',{'all_validated_sequences':len(source),'rgb_screen_sequences':len(selected),'max_sequences_per_batch':args.scenes_per_batch,'minimum_frames':110,'frame_limit':120,'selection':'deterministic SHA256 source order, no labels or reconstruction error','source_manifest_sha256':sha256_file(manifest),'official_benchmark':False,'training_ready':False})
def configure():
 pipeline.DATA=OUT;pipeline.ASSET=ASSET;pipeline.SOURCE_CONFIG=CFG;pipeline.ALLOW_RESUME=True

def select(args):
 candidates=[]
 for p in sorted(ASSET.glob('matched_candidates_*.json')):candidates.extend(json.loads(p.read_text()))
 # The pilot's complete candidate corpus was used in development; quarantine its
 # subjects/motions/recordings from validation/test even if not in its 15 clips.
 previous=read_jsonl(DATA/'prepared/motionttt_training_pilot_v1/manifests/clips.jsonl')
 smoke=DATA/'versions/formal_smoke/prepared/manifests/clips.jsonl'
 if smoke.exists():previous.extend(read_jsonl(smoke))
 old={k:{r[k] for r in previous} for k in GROUP_KEYS}
 old_batch='20221024_3-10_100_batch01handhair_static_highSchoolGym'
 unique={}
 for r in sorted(candidates,key=lambda r:r['candidate_id']):unique.setdefault(r['clip_id'],r)
 assigned={'train':[],'validation':[],'test':[]};blocked=[]
 for r in unique.values():
  person=r['person_group_id'];score=int(hashlib.sha256(('20261004/'+person).encode()).hexdigest()[:8],16)/2**32
  split='train' if score<.7 else 'validation' if score<.85 else 'test'
  if any(r[k] in old[k] for k in GROUP_KEYS) or r['sequence'].startswith(old_batch):split='train'
  assigned[split].append(r)
 # Subject partition is deterministic. Reserve all test motion/recording/view
 # groups first; remove conflicts from the other partitions, never relabel them.
 accepted=[];reserved={k:set() for k in GROUP_KEYS}
 for split in ['test','validation','train']:
  current=[]
  for r in assigned[split]:
   conflicts=[k for k in GROUP_KEYS if r[k] in reserved[k]]
   if conflicts:blocked.append({'candidate_id':r['candidate_id'],'split':split,'reason':'heldout_source_conflict','keys':conflicts});continue
   current.append({**r,'split':split,'previously_used_in_development':any(r[k] in old[k] for k in GROUP_KEYS)})
  accepted.extend(current)
  for r in current:
   for k in GROUP_KEYS:reserved[k].add(r[k])
 groups=connected_source_groups(accepted)
 for i,r in enumerate(accepted):r['source_group']=groups[i]
 verify_disjoint_sources(accepted)
 counts={s:sum(r['split']==s for r in accepted) for s in assigned}
 if not all(counts.values()):raise ValueError('A requested source-disjoint split is empty; revise source coverage without inspecting reconstruction scores')
 existing=ASSET/'selection.json'
 if existing.exists() and json.loads(existing.read_text())!=accepted:raise ValueError('Refusing to change frozen holdouts; create a new dataset version')
 js(existing,accepted);js(ASSET/'split_rejections.json',blocked)
 js(ASSET/'split_report.json',{'selected':len(accepted),'counts':counts,'group_keys':list(GROUP_KEYS),'source_disjoint_verified':True,'excluded_conflicts':len(blocked),'candidate_count':len(unique),'seed':20261004,'split_manifest_frozen':True,'previous_development_excluded_from_holdouts':True,'strategy':'subject SHA256 70/15/15 then test-priority motion/recording/view conflict exclusion','selection_sha256':sha256_file(ASSET/'selection.json')})
 # This is a numeric correspondence gate, not an invented manual visual review.
 js(ASSET/'projection_review.json',{'approved':True,'selection_sha256':sha256_file(ASSET/'selection.json'),'review_kind':'automatic_three_frame_geometric_correspondence','manual_visual_review_completed':False,'readiness_level':'rgb_reference_correspondence_numeric_gate_passed','criteria':{'inside_fraction_min':.8,'runner_up_margin_min':.15},'formal_benchmark':False})
 print(json.dumps(counts),flush=True)
def extract(args):
 from motionttt.backbones.external_rgb_extractor import factory
 torch.set_num_threads(2)
 rows=[]
 for p in sorted((OUT/'manifests').glob('inputs_worker_*.json')):rows.extend(json.loads(p.read_text()))
 completed=[];failed=[];resident_frontend=None;resident_config=None
 for row in rows[args.rank::args.workers]:
  ident=row['candidate_id'];op=OUT/'observations'/(ident+'.npz');receipt=ASSET/'frontend_receipts'/(ident+'.json')
  try:
   if receipt.exists():
    result=json.loads(receipt.read_text())
    if not op.exists() or sha256_file(op)!=result['observations_sha256']:raise ValueError('Existing observation hash mismatch')
    for key in ['video','camera','labels']:
     if row[key+'_sha256']!=result[key+'_sha256']:raise ValueError('Prepared input changed during observation resume')
   else:
    cfg=json.loads(Path(row['frontend_config']).read_text());cfg.update(ambiguous_frame_policy='exclude',geometry_consistency=True,geometry_shift_fraction=.03,geometry_consistency_max_fraction=.015)
    js(row['frontend_config'],cfg)
    transient={'camera_file','frame_root','maximum_frames','person_id','source_group'}
    fixed={k:v for k,v in cfg.items() if k not in transient}
    if resident_frontend is None:
     resident_frontend=factory(cfg);resident_config=fixed
    elif fixed!=resident_config:raise ValueError('Frozen frontend configuration changed across clips')
    frontend=copy.copy(resident_frontend);frontend.config=dict(cfg);start=time.time();obs=frontend.extract_video(Path(row['video']));obs=dataclasses.replace(obs,clip_id=row['clip_id']);obs.validate();save_observation_bundle(obs,op)
    result={**row,'observations':str(op),'observations_sha256':sha256_file(op),'frame_count':len(obs.frame_ids),'num_points':obs.uv.shape[1],'observation_protocol':obs.metadata.get('protocol'),'frontend_config_sha256':sha256_file(row['frontend_config']),'reliable_fraction':float(obs.reliable_visible.float().mean()),'observed_frames':int(obs.reliable_visible.any(-1).sum()),'feature_frames':int((obs.features.abs().sum(tuple(range(1,obs.features.ndim)))>0).sum()),'elapsed_seconds':time.time()-start,'labels_loaded_by_frontend':False,'training_ready':False,'readiness_level':'rgb_features_prepared_pending_visual_acceptance'}
    js(receipt,result);del frontend;torch.cuda.empty_cache()
   completed.append(result);print(json.dumps({'candidate':ident,'stage':'observations','reliable_fraction':result['reliable_fraction']}),flush=True)
  except Exception as e:
   failed.append({'candidate_id':ident,'error_type':type(e).__name__,'reason':str(e)});traceback.print_exc()
  js(ASSET/f'observation_worker_{args.rank}.json',{'records':completed,'failures':failed})
 if failed:raise RuntimeError('Observation extraction failures; see worker report')
def verify(args):
 rows=[json.loads(p.read_text()) for p in sorted((ASSET/'frontend_receipts').glob('*.json'))];verify_disjoint_sources(rows)
 expected=json.loads((ASSET/'selection.json').read_text());known={r['clip_id'] for r in rows}
 failures=[]
 for r in rows:
  for key in ['video','camera','labels','observations']:
   if sha256_file(r[key])!=r[key+'_sha256']:failures.append({'clip_id':r['clip_id'],'file':key,'error':'hash mismatch'})
  obs=load_observation_bundle(r['observations']);obs.validate()
  if obs.clip_id!=r['clip_id'] or obs.person_id!=r['person_id'] or obs.source_group!=r['source_group']:failures.append({'clip_id':r['clip_id'],'error':'observation source identity mismatch'})
  if len(obs.frame_ids)!=r['frames']:failures.append({'clip_id':r['clip_id'],'error':'frame count mismatch'})
 missing=[r['clip_id'] for r in expected if r['clip_id'] not in known]
 write_jsonl(OUT/'manifests/clips.jsonl',rows,overwrite=True)
 js(OUT/'manifests/readiness.json',{'prepared_clips':len(rows),'frames':sum(r['frame_count'] for r in rows),'counts':{s:sum(r['split']==s for r in rows) for s in ['train','validation','test']},'missing_observations':missing,'failures':failures,'file_integrity_passed':not failures,'source_disjoint_verified':True,'labels_separate':True,'all_frontends_label_free':all(not r['labels_loaded_by_frontend'] for r in rows),'manual_visual_acceptance_completed':False,'training_ready':False,'natural_visibility_verified':False,'official_benchmark':False,'camera_protocol':'known benchmark cameras, upright portrait correction v2, RGB selected fixed crops','rgb_source':'MP4/H264, not original PNG release','source_batches':len({r['source_rendering_batch'] for r in rows}),'seconds':sum(r['frame_count']/30 for r in rows),'unique_persons':len({r['person_group_id'] for r in rows}),'unique_source_motions':len({r['source_motion_id'] for r in rows}),'independent_source_groups':len(set(connected_source_groups(rows).values())),'reliability_coverage_is_not_physical_visibility':True,'camera_protocol_version':2,'body_model_official_version_verified':False,'prepared_manifest_sha256':sha256_file(OUT/'manifests/clips.jsonl')})
 if missing or failures:raise RuntimeError('Dataset incomplete; see readiness report')
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['index','screen','associate','select','materialize','extract','verify'],required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--scenes-per-batch',type=int,default=64);a=p.parse_args();torch.set_num_threads(2);configure()
 if a.stage in ['screen','materialize','extract']:
  if torch.cuda.device_count()!=1:raise ValueError('Expose one reserved GPU per data worker')
  torch.cuda.set_device(0)
 if a.stage in ['screen','associate','materialize']:getattr(pipeline,a.stage)(a)
 else:globals()[a.stage](a)
if __name__=='__main__':main()
