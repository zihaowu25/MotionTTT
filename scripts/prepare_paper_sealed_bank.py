"""Strict new-source arm/leg, left/right, 0.5/1/2-second evaluation banks."""
from pathlib import Path
import sys,json,argparse,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_paper_ttt as prep
from motionttt.runtime import sha256_file
PARENT=prep.OUT
OUT=ROOT/'assets/paper_evaluation/sealed_v3'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_paper_sealed_v3')
SOURCE_ASSET=ROOT/'assets/preparation/paper_sealed_v3'

def configure():prep.OUT=OUT

def plan():
 assert not(OUT/'preparation_plan.json').exists();OUT.mkdir(parents=True,exist_ok=True)
 review=json.loads((SOURCE_ASSET/'visual_audit/review.json').read_text());assert review['approved'] and review['actual_image_inspection'];manifest=DATA/'manifests/clips.jsonl';assert review['manifest_sha256']==sha256_file(manifest);assert review['plan_sha256']==sha256_file(SOURCE_ASSET/'plan.json');assert all(sha256_file(s['path'])==s['sha256'] for s in review['sheets'])
 rows=[json.loads(x) for x in manifest.read_text().splitlines()];source_plan=json.loads((SOURCE_ASSET/'plan.json').read_text());actors=['/'.join(r['source_motion_id'].split('/')[:2]) for r in rows];assert len(set(actors))==len(actors) and not(set(actors)&set(source_plan['existing_AMASS_actor_prefix']))
 shutil.copyfile(PARENT/'frontend_provider_config.json',OUT/'frontend_provider_config.json');jobs=[];labels={}
 for row in sorted(rows,key=lambda r:hashlib.sha256(r['clip_id'].encode()).hexdigest()):
  public={k:row[k] for k in ('candidate_id','clip_id','split','source_group','observations','observations_sha256','frontend_config','frontend_config_sha256','source_motion_id','source_rendering_batch','camera_group_id','person_group_id','recording_id')};public['split']='sealed_test'
  labels[row['candidate_id']]={k:row[k] for k in ('labels','labels_sha256','observations','observations_sha256','source_motion_id','motion_sha256','person_group_id','recording_id','source_group','split')}
  for part,pid in [('arm',2),('arm',3),('leg',4),('leg',5)]:
   for seconds in [.5,1.,2.]:jobs.append({'id':row['candidate_id']+'_'+part+str(pid)+f'_D{seconds:g}','row':public,'split':'sealed_test','source_group':row['source_group'],'part':part,'part_id':pid,'duration':seconds,'seed':202610050900+len(jobs)*100})
 prep.write(OUT/'offline_labels.json',labels);prep.write(OUT/'preparation_plan.json',{'jobs':jobs,'config_sha256':sha256_file(OUT/'frontend_provider_config.json'),'source_files':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'scripts/prepare_paper_ttt.py',*sorted((ROOT/'motionttt/ttt').glob('*.py'))]},'source_review_sha256':sha256_file(SOURCE_ASSET/'visual_audit/review.json'),'source_manifest_sha256':sha256_file(manifest),'AMASS_actor_prefix_disjoint':True,'person_motion_recording_camera_disjoint':True,'sources':len(rows),'target50_met':len(rows)>=50,'labels_read_by_preparation':False,'selection_reads_reconstruction_errors':False,'protocol':'physical D+S; observed support selection; all 12 limb-duration conditions included','parent_training_run':str(PARENT)})
 for directory in ['training','controls']:
  target=OUT/directory
  if not target.exists():target.symlink_to(PARENT/directory,target_is_directory=True)
 print('sealed banks planned',len(jobs),'conditions',len(rows),'sources',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker','index','review','predict','controls','body','evaluate','full_metrics','render']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=2);x=p.parse_args();configure()
 if x.mode=='plan':plan()
 elif x.mode=='worker':prep.worker(x.rank,x.workers)
 elif x.mode=='index':prep.index()
 elif x.mode=='review':
  import review_paper_ttt as review;review.OUT=OUT;review.export(False)
 elif x.mode=='predict':
  import predict_paper_ttt as inference;inference.OUT=OUT;inference.inference(x.rank,x.workers,True)
 elif x.mode=='controls':
  import predict_paper_controls as controls;controls.OUT=OUT;controls.run(x.rank,x.workers)
 elif x.mode=='body':
  import export_paper_ttt_body as body;body.OUT=OUT;body.export(x.rank,x.workers)
 elif x.mode=='evaluate':
  import evaluate_paper_ttt as evaluator;evaluator.OUT=OUT;evaluator.evaluate();summary=json.loads((OUT/'evaluation/summary.json').read_text());summary.update(formal_sealed_test=True,official_benchmark=False,strict_AMASS_actor_prefix_disjoint=True,scope='prospective seven-source-or-actual-count BEDLAM MP4 research split; known camera and frozen root; insufficient target50; backbone pretraining overlap unverified');prep.write(OUT/'evaluation/summary.json',summary)
 elif x.mode=='full_metrics':
  import runpy;runpy.run_path(str(ROOT/'scripts/evaluate_paper_body.py'),run_name='__main__')
 else:
  import render_paper_ttt as renderer;renderer.OUT=OUT;renderer.main(x.workers)
