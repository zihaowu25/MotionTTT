"""New source-disjoint RGB records for a fixed diagnostic candidate."""
from pathlib import Path
import sys,json,argparse,hashlib,zipfile
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_formal_dataset as form
import prepare_training_pilot as pipeline
from motionttt.data.scene_geometry import body_motion_reference
from motionttt.data.manifests import GROUP_KEYS,connected_source_groups,sha256_file,write_jsonl
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM')
OUT=DATA/'prepared/motionttt_confirmation_v1'
ASSET=ROOT/'assets/preparation/confirmation_v1'
CFG=ASSET/'data_config.json'
DOC=ROOT/'skills/plan/046_20261005_geometry_confirmation_protocol.md'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def existing():
 rows=[]
 for path in [DATA/'prepared/motionttt_formal_v1/manifests/clips.jsonl',DATA/'prepared/motionttt_training_pilot_v1/manifests/clips.jsonl',DATA/'versions/formal_smoke/prepared/manifests/clips.jsonl']:
  if path.exists():rows.extend(json.loads(x) for x in path.read_text().splitlines())
 return rows
def bind():
 p=json.loads((ASSET/'plan.json').read_text());assert p['source_sha256']==sha256_file(__file__) and p['document_sha256']==sha256_file(DOC)
 for k,h in p['source_files'].items():assert sha256_file(ROOT/k)==h
 assert p['candidate_frozen_v9_calibration_sha256']==sha256_file(ROOT/'assets/diagnostics/sampler_geometry_v9/calibration.json')
 return p
def configure():
 form.OUT=OUT;form.ASSET=ASSET;form.CFG=CFG;form.configure();pipeline._SOURCE_RECORDS=None
def plan():
 ASSET.mkdir(parents=True,exist_ok=True);assert not(ASSET/'plan.json').exists()
 pool=json.loads((ROOT/'assets/diagnostics/confirmation_source_candidates/disjoint_motion_pool.json').read_text())['records'];old=existing();known={k:{r[k] for r in old if k in r} for k in GROUP_KEYS};known_sha={r['motion_sha256'] for r in old if 'motion_sha256' in r};chosen=[];people=set();motions=set();seqs=set()
 for r in sorted(pool,key=lambda r:digest(r['source']['sequence']+'/'+r['body'])):
  ref=body_motion_reference({'Body':r['body'],'Comment':'start_frame=1'});person=ref.subject.split('_posed_',1)[0];seq=r['source']['sequence'];record=r['source']['source_rendering_batch']+'/'+seq
  if person in known['person_group_id'] or r['source_motion_id'] in known['source_motion_id'] or r['motion_sha256'] in known_sha or record in known['recording_id'] or record in known['camera_group_id']:continue
  if person in people or r['source_motion_id'] in motions or seq in seqs:continue
  chosen.append(r);people.add(person);motions.add(r['source_motion_id']);seqs.add(seq)
  if len(chosen)==24:break
 assert len(chosen)>=8,len(chosen)
 manifest=DATA/'versions/confirmation_v1/manifests/sequences.jsonl';write_jsonl(manifest,[r['source'] for r in chosen],overwrite=False)
 cfg=json.loads((ROOT/'configs/data/bedlam_formal.json').read_text());cfg.update(source_manifest=str(manifest.relative_to(DATA.parent)),output_dir=str(OUT.relative_to(DATA.parent)));form.js(CFG,cfg)
 # Extract all bodies needed to disambiguate fixed RGB tracks; no metrics used.
 extracted={}
 with zipfile.ZipFile(DATA/'raw/motions/gendered_ground_truth.zip') as archive:
  for r in chosen:
   scene=json.loads(Path(r['source']['scene']).read_text())
   for body in scene['bodies']:
    rel=body_motion_reference(body).relative_path;assert not rel.is_absolute() and '..' not in rel.parts;path=DATA/'raw/motions/selected'/rel
    if not path.exists():raw=archive.read('gendered_ground_truth/'+str(rel));path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    extracted[str(rel)]=sha256_file(path)
 p={'source_sha256':sha256_file(__file__),'document_sha256':sha256_file(DOC),'source_files':{str(q.relative_to(ROOT)):sha256_file(q) for q in [ROOT/'scripts/prepare_formal_dataset.py',ROOT/'scripts/prepare_training_pilot.py',ROOT/'motionttt/data/preparation.py']},'candidate_frozen_v9_calibration_sha256':sha256_file(ROOT/'assets/diagnostics/sampler_geometry_v9/calibration.json'),'candidate_basis_seeds':[20261005,20261006,20261007],'candidate_similarity_lr':.006968142606265848,'control_full2d_lr':.00817050402017486,'control_translation_lr':.006508099022575809,'candidates':chosen,'manifest_sha256':sha256_file(manifest),'motion_sha256':extracted,'existing_group_keys':{k:sorted(v) for k,v in known.items()},'existing_motion_sha256':sorted(known_sha),'formal_test_labels_accessed':False,'selection_reads_metrics':False}
 form.js(ASSET/'plan.json',p);print('fixed source scenes',len(chosen),flush=True)
def select():
 p=bind();matched=[]
 for q in sorted(ASSET.glob('matched_candidates_*.json')):matched.extend(json.loads(q.read_text()))
 targets={(r['source']['sequence'],r['body']) for r in p['candidates']};qualified=[r for r in matched if (r['sequence'],r['reference_body']) in targets];chosen=[];reserved={k:set() for k in GROUP_KEYS};reserved_sha=set()
 for r in sorted(qualified,key=lambda r:digest(r['clip_id'])):
  assert all(r[k] not in p['existing_group_keys'][k] for k in GROUP_KEYS) and r['motion_sha256'] not in p['existing_motion_sha256']
  if any(r[k] in reserved[k] for k in GROUP_KEYS) or r['motion_sha256'] in reserved_sha:continue
  chosen.append(dict(r,split='validation',previously_used_in_development=False))
  for k in GROUP_KEYS:reserved[k].add(r[k])
  reserved_sha.add(r['motion_sha256'])
  if len(chosen)==10:break
 form.js(ASSET/'qualification.json',{'RGB_matched_targets':len(qualified),'retained':len(chosen),'no_reconstruction_score_selection':True,'minimum_required':8})
 assert len(chosen)>=8,'Too few independent fixed candidates; preserve reports before extending source screening'
 groups=connected_source_groups(chosen)
 for i,r in enumerate(chosen):r['source_group']=groups[i]
 assert len(set(groups.values()))==len(chosen)
 form.js(ASSET/'selection.json',chosen)
 form.js(ASSET/'projection_review.json',{'approved':True,'selection_sha256':sha256_file(ASSET/'selection.json'),'review_kind':'automatic_three_frame_geometric_correspondence','manual_visual_review_completed':False,'readiness_level':'new_RGB_correspondence_numeric_gate_only','formal_benchmark':False})
 print('new independent retained',len(chosen),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','screen','associate','select','materialize','extract','verify']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);args=p.parse_args();torch.set_num_threads(2)
 if args.stage=='plan':plan();return
 bind();configure()
 if args.stage=='select':select()
 elif args.stage in ['screen','associate','materialize']:getattr(pipeline,args.stage)(args)
 else:getattr(form,args.stage)(args)
if __name__=='__main__':main()
