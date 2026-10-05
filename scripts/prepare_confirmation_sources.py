"""Extend fixed new subjects to several raw scenes, without metric selection."""
from pathlib import Path
import sys,json,argparse,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_geometry_confirmation as base
from motionttt.data.scene_geometry import body_motion_reference
from motionttt.data.manifests import sha256_file,write_jsonl
DATA=base.DATA;OLD=ROOT/'assets/preparation/confirmation_v1'
base.OUT=DATA/'prepared/motionttt_confirmation_v2'
base.ASSET=ROOT/'assets/preparation/confirmation_v2'
base.CFG=base.ASSET/'data_config.json'
base.DOC=ROOT/'skills/plan/047_20261005_confirmation_source_extension.md'
def plan():
 p=json.loads((OLD/'plan.json').read_text());assert json.loads((OLD/'qualification.json').read_text())['retained']==5
 pool=json.loads((ROOT/'assets/diagnostics/confirmation_source_candidates/disjoint_motion_pool.json').read_text())['records'];chosen=list(p['candidates']);keys={(r['source']['sequence'],r['body']) for r in chosen};counts={};known=p['existing_group_keys']
 for r in chosen:
  person=r['body'].rsplit('_',1)[0].split('_posed_',1)[0];counts[person]=counts.get(person,0)+1
 for r in sorted(pool,key=lambda r:base.digest(r['source']['sequence']+'/'+r['body'])):
  ref=body_motion_reference({'Body':r['body'],'Comment':'start_frame=1'});person=ref.subject.split('_posed_',1)[0];key=(r['source']['sequence'],r['body']);record=r['source']['source_rendering_batch']+'/'+r['source']['sequence']
  if key in keys or counts.get(person,0)>=4:continue
  if person in known['person_group_id'] or r['source_motion_id'] in known['source_motion_id'] or r['motion_sha256'] in p['existing_motion_sha256'] or record in known['recording_id'] or record in known['camera_group_id']:continue
  chosen.append(r);keys.add(key);counts[person]=counts.get(person,0)+1
 scenes={r['source']['sequence']:r['source'] for r in chosen};assert len(counts)>=8
 asset=base.ASSET;asset.mkdir(parents=True,exist_ok=True);assert not(asset/'plan.json').exists();manifest=DATA/'versions/confirmation_v2/manifests/sequences.jsonl';write_jsonl(manifest,[scenes[k] for k in sorted(scenes)],overwrite=False)
 cfg=json.loads((OLD/'data_config.json').read_text());cfg.update(source_manifest=str(manifest.relative_to(DATA.parent)),output_dir=str(base.OUT.relative_to(DATA.parent)));base.form.js(base.CFG,cfg);extracted={}
 with zipfile.ZipFile(DATA/'raw/motions/gendered_ground_truth.zip') as archive:
  for scene in scenes.values():
   for body in json.loads(Path(scene['scene']).read_text())['bodies']:
    rel=body_motion_reference(body).relative_path;assert not rel.is_absolute() and '..' not in rel.parts;path=DATA/'raw/motions/selected'/rel
    if not path.exists():raw=archive.read('gendered_ground_truth/'+str(rel));path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    extracted[str(rel)]=sha256_file(path)
 oldscreen=[]
 for q in sorted((OLD/'screen').glob('worker_*.json')):oldscreen.extend(json.loads(q.read_text()))
 (asset/'screen').mkdir(exist_ok=True)
 for rank in range(8):
  seqset=set(sorted(scenes)[rank::8]);base.form.js(asset/'screen'/f'worker_{rank}.json',[r for r in oldscreen if r['sequence'] in seqset])
 p.update(source_sha256=sha256_file(ROOT/'scripts/prepare_geometry_confirmation.py'),extension_source_sha256=sha256_file(__file__),document_sha256=sha256_file(base.DOC),original_protocol_sha256=sha256_file(ROOT/'skills/plan/046_20261005_geometry_confirmation_protocol.md'),parent_plan_sha256=sha256_file(OLD/'plan.json'),candidates=chosen,manifest_sha256=sha256_file(manifest),motion_sha256=extracted,screen_reuse_sha256={str(q.relative_to(ROOT)):sha256_file(q) for q in sorted((OLD/'screen').glob('worker_*.json'))},screen_target_records=len(chosen),unique_source_scenes=len(scenes),max_candidates_per_person=4)
 base.form.js(asset/'plan.json',p);print('expanded targets/scenes/subjects',len(chosen),len(scenes),len(counts),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','screen','associate','select','materialize','extract','verify']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);args=p.parse_args();base.torch.set_num_threads(2)
 if args.stage=='plan':plan();return
 bound=base.bind();assert bound['extension_source_sha256']==sha256_file(__file__) and bound['original_protocol_sha256']==sha256_file(ROOT/'skills/plan/046_20261005_geometry_confirmation_protocol.md');base.configure()
 if args.stage=='select':base.select()
 elif args.stage in ['screen','associate','materialize']:getattr(base.pipeline,args.stage)(args)
 else:getattr(base.form,args.stage)(args)
if __name__=='__main__':main()
