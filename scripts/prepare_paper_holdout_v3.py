"""New BEDLAM source holdout, selected before any reconstruction metrics."""
from pathlib import Path
import sys,json,argparse,zipfile,hashlib
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_geometry_confirmation as base
from motionttt.data.scene_geometry import body_motion_reference
from motionttt.data.manifests import GROUP_KEYS,connected_source_groups,sha256_file,write_jsonl
DATA=base.DATA
OUT=DATA/'prepared/motionttt_paper_sealed_v3';ASSET=ROOT/'assets/preparation/paper_sealed_v3';CFG=ASSET/'data_config.json'

def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def gate():
 p=json.loads((ASSET/'plan.json').read_text());assert p['source_sha256']==sha256_file(__file__);assert all(sha256_file(ROOT/k)==v for k,v in p['source_files'].items());return p

def configure():
 base.OUT=OUT;base.ASSET=ASSET;base.CFG=CFG;base.bind=gate;base.configure()

def plan():
 assert not(ASSET/'plan.json').exists();ASSET.mkdir(parents=True,exist_ok=True)
 old=base.existing();old+=[json.loads(x) for x in (DATA/'prepared/motionttt_confirmation_v2/manifests/clips.jsonl').read_text().splitlines()]
 known={k:{r[k] for r in old if k in r} for k in GROUP_KEYS};known_sha={r['motion_sha256'] for r in old if 'motion_sha256' in r};known_actor={'/'.join(r['source_motion_id'].split('/')[:2]) for r in old}
 pool=json.loads((ROOT/'assets/diagnostics/confirmation_source_candidates/disjoint_motion_pool.json').read_text())['records'];chosen=[];counts={};eligible=0
 for r in sorted(pool,key=lambda r:digest(r['source']['sequence']+'/'+r['body'])):
  ref=body_motion_reference({'Body':r['body'],'Comment':'start_frame=1'});person=ref.subject.split('_posed_',1)[0];record=r['source']['source_rendering_batch']+'/'+r['source']['sequence']
  if '/'.join(r['source_motion_id'].split('/')[:2]) in known_actor or person in known['person_group_id'] or r['source_motion_id'] in known['source_motion_id'] or r['motion_sha256'] in known_sha or record in known['recording_id'] or record in known['camera_group_id']:continue
  eligible+=1
  chosen.append(r);counts[person]=counts.get(person,0)+1
 if not chosen:raise ValueError('No unseen sources; acquire another licensed source pool')
 scenes={r['source']['sequence']:r['source'] for r in chosen};manifest=DATA/'versions/paper_sealed_v3/manifests/sequences.jsonl';write_jsonl(manifest,[scenes[k] for k in sorted(scenes)],overwrite=False)
 cfg=json.loads((ROOT/'configs/data/bedlam_formal.json').read_text());cfg.update(source_manifest=str(manifest.relative_to(DATA.parent)),output_dir=str(OUT.relative_to(DATA.parent)));base.form.js(CFG,cfg)
 extracted={}
 with zipfile.ZipFile(DATA/'raw/motions/gendered_ground_truth.zip') as archive:
  for s in scenes.values():
   for body in json.loads(Path(s['scene']).read_text())['bodies']:
    rel=body_motion_reference(body).relative_path;assert not rel.is_absolute() and '..' not in rel.parts;path=DATA/'raw/motions/selected'/rel
    if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read('gendered_ground_truth/'+str(rel)))
    extracted[str(rel)]=sha256_file(path)
 # Reuse raw RGB detection screening only, never reconstruction predictions.
 reuse=[]
 for parent in ['confirmation_v1','confirmation_v2','paper_sealed_v2']:
  for p in (ROOT/'assets/preparation'/parent/'screen').glob('worker_*.json'):reuse.extend(json.loads(p.read_text()))
 seen={};[seen.setdefault(r['sequence'],r) for r in reuse if r['sequence'] in scenes]
 for rank in range(2):
  seqset=set(sorted(scenes)[rank::2]);base.form.js(ASSET/'screen'/f'worker_{rank}.json',[r for k,r in seen.items() if k in seqset])
 base.form.js(ASSET/'plan.json',{'source_sha256':sha256_file(__file__),'source_files':{str(q.relative_to(ROOT)):sha256_file(q) for q in [ROOT/'scripts/prepare_formal_dataset.py',ROOT/'scripts/prepare_training_pilot.py',ROOT/'motionttt/data/preparation.py']},'candidates':chosen,'manifest_sha256':sha256_file(manifest),'motion_sha256':extracted,'existing_group_keys':{k:sorted(v) for k,v in known.items()},'existing_motion_sha256':sorted(known_sha),'existing_AMASS_actor_prefix':sorted(known_actor),'actor_key_rule':'first two path components, conservatively excluding ambiguous shared folders','selection_reads_reconstruction_metrics':False,'candidate_people':len(counts),'candidate_scenes':len(scenes),'eligible_records':eligible,'target_independent_sources':50,'source_pool_shortfall':len(counts)<50,'shortfall_rule':'report all available qualified unseen source groups; never add samples based on reconstruction outcomes','protocol_document_sha256':sha256_file(ROOT/'skills/plan/052_20261005_paper_experiment_protocol.md'),'previously_used_for_reconstruction_analysis':False})
 print('sealed candidate people/scenes',len(counts),len(scenes),flush=True)

def select():
 p=gate();matched=[]
 for q in sorted(ASSET.glob('matched_candidates_*.json')):matched.extend(json.loads(q.read_text()))
 targets={(r['source']['sequence'],r['body']) for r in p['candidates']};qualified=[r for r in matched if (r['sequence'],r['reference_body']) in targets];selected=[];reserved={k:set() for k in GROUP_KEYS};motion_sha=set();reserved_actors=set()
 for r in sorted(qualified,key=lambda r:digest(r['clip_id'])):
  assert all(r[k] not in p['existing_group_keys'][k] for k in GROUP_KEYS) and r['motion_sha256'] not in p['existing_motion_sha256']
  actor='/'.join(r['source_motion_id'].split('/')[:2]);assert actor not in p['existing_AMASS_actor_prefix']
  if actor in reserved_actors or any(r[k] in reserved[k] for k in GROUP_KEYS) or r['motion_sha256'] in motion_sha:continue
  selected.append(dict(r,split='test',previously_used_in_development=False))
  for k in GROUP_KEYS:reserved[k].add(r[k])
  motion_sha.add(r['motion_sha256']);reserved_actors.add(actor)
 if not selected:raise ValueError('No RGB/GT correspondence-qualified new sources')
 groups=connected_source_groups(selected)
 for i,r in enumerate(selected):r['source_group']=groups[i]
 base.form.js(ASSET/'selection.json',selected);base.form.js(ASSET/'qualification.json',{'candidate_people':p['candidate_people'],'RGB_matched_targets':len(qualified),'retained':len(selected),'independent_source_groups':len(set(groups.values())),'selection_reads_reconstruction_metrics':False,'target50_met':len(set(groups.values()))>=50});base.form.js(ASSET/'projection_review.json',{'approved':True,'selection_sha256':sha256_file(ASSET/'selection.json'),'review_kind':'automatic_three_frame_geometric_correspondence','manual_visual_review_completed':False,'formal_benchmark':False});print('retained new sealed sources',len(selected),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','screen','associate','select','materialize','extract','verify']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=2);x=p.parse_args();torch.set_num_threads(2)
 if x.stage=='plan':plan()
 else:
  gate();configure()
  if x.stage=='select':select()
  elif x.stage in ['screen','associate','materialize']:getattr(base.pipeline,x.stage)(x)
  else:getattr(base.form,x.stage)(x)
