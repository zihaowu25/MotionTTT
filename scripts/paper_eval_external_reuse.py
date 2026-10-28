"""Audit reusable native EMDB baseline predictions without reading evaluation labels."""
from pathlib import Path
import argparse,collections,functools,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
from motionttt.paths import rebase_dataset_references
RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1'
OLD=ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/remaining_tables_20261010'
@functools.lru_cache(maxsize=None)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(path):return rebase_dataset_references(json.loads(Path(path).read_text()))
def write(path,x):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 p=path.with_suffix(path.suffix+'.partial');p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');p.replace(path)
def ref(p):return dict(path=str(p),sha256=sha(str(p)))
def commit_exists(repo,commit):
 return subprocess.run(['git','-c','safe.directory='+str(repo),'-C',str(repo),'cat-file','-e',commit+'^{commit}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
def main():
 from motionttt.experiments.gem.inference import forbid_labels
 out=RUN/'data/external_baselines';out.mkdir(parents=True,exist_ok=True)
 helpers={sha(str(p)):p for p in (OLD/'helpers').glob('infer_*.py')}
 base=ROOT/'assets/checkpoints/cycleadapt/official_gdrive_1ZxaM8VCB/extracted/base_data'
 specs=dict(wham=dict(label='WHAM',repo='/kling_test/gen4/wuzihao08/open-source/WHAM',
   checkpoints=['/kling_test/gen4/wuzihao08/open-source/WHAM/checkpoints/wham_vit_w_3dpw.pth.tar'],variants=['TTT']),
   gvhmr=dict(label='GVHMR',repo='/kling_test/gen4/wuzihao08/open-source/GVHMR',
   checkpoints=['/kling_test/gen4/wuzihao08/open-source/GVHMR/inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt'],variants=['TTT']),
   cycleadapt=dict(label='CYCLEADAPT',repo='/kling_test/gen4/wuzihao08/open-source/CycleAdapt_RELEASE',
   checkpoints=[str(base/'pretrained_models/hmr_basemodel.pt'),str(base/'pretrained_models/md_basemodel.pt')],variants=['Frozen','TTT']))
 plan=read(RUN/'plan.json');cases=[x for x in plan['cases'] if x['dataset']=='emdb'];assert len(cases)==210
 supplement_path=RUN/'data/case_binding_supplement_v1.json'
 supplement=read(supplement_path)
 if not supplement.get('metadata_only') or supplement.get('numeric_inputs_changed') is not False:raise ValueError('Unapproved numerical metadata migration')
 supplements={x['case']:x for x in supplement['entries']}
 rows=[];commits={}
 with forbid_labels():
  for method,spec in specs.items():
   weights=[]
   for p in spec['checkpoints']:
    weights.append(dict(path=p,sha256=sha(p)) if Path(p).exists() else dict(path=p,missing=True))
   for item in cases:
    p=Path(item['path']);case=read(p);folder=OLD/(method+'_emdb_v1')/case['id']/spec['label']
    r=dict(case=case['name'],id=case['id'],method=method,case_descriptor=ref(p),dataset='emdb',
           track=case['track'],subject=case['subject'],source_group=case['source_group'],status='incompatible',reasons=[])
    receipt=folder/'receipt.json'
    try:
     if sha(str(p))!=item['sha256']:raise ValueError('Case descriptor changed after plan binding')
     if case['name'] in supplements:
      extra=supplements[case['name']]
      if extra['old_case']['sha256']!=sha(str(p)) or extra['input_manifest']!=case['bindings']['input_manifest']:raise ValueError('Supplement case/manifest binding differs')
      case['bindings']={**extra['bindings'],**case['bindings']}
      r['case_binding_supplement']=ref(supplement_path)
     if not receipt.exists():raise FileNotFoundError('Missing inference receipt')
     d=read(receipt);r['receipt']=ref(receipt)
     if not d.get('complete') or d.get('labels_read') is not False:raise ValueError('Receipt incomplete or label boundary not established')
     if not d.get('known_camera'):raise ValueError('Camera track differs')
     manifest=case['bindings']['input_manifest'];camera=case['bindings']['camera']
     if sha(manifest['path'])!=manifest['sha256'] or d['input_manifest_sha256']!=manifest['sha256']:raise ValueError('Input manifest SHA differs after approved path-only relocation')
     m=read(manifest['path'])
     if d['protocol_sha256']!=m['protocol_sha256']:raise ValueError('Protocol SHA differs')
     if sha(camera['path'])!=camera['sha256'] or camera['sha256']!=m['camera_sha256']:raise ValueError('Camera binding differs')
     if d['helper_sha256'] not in helpers:raise ValueError('Archived inference helper missing')
     helper=helpers[d['helper_sha256']];r['inference_helper']=ref(helper)
     key=(spec['repo'],d['source_commit'])
     if key not in commits:commits[key]=commit_exists(*key)
     r['source_commit']=d['source_commit'];r['source_repository']=spec['repo'];r['source_commit_available']=commits[key]
     if not commits[key]:raise ValueError('Archived native source commit is unavailable')
     expected=d['checkpoint_sha256'];expected=expected if isinstance(expected,list) else [expected]
     actual=[w.get('sha256') for w in weights]
     if expected!=actual:raise ValueError('Current checkpoint identity unavailable or differs')
     r['model_checkpoints']=weights;r['camera']=camera;r['input_manifest']=manifest
     r['input_manifest_recorded_sha256_before_relocation']=json.loads(receipt.read_text())['input_manifest_sha256']
     r['relocation_ledger']=ref(ROOT/'assets/manifests/dataset_path_relocation.json')
     r['source_frame_ids']=m['source_frame_ids'];r['ownership_local_frames']=m['local_score_frames']
     with np.load(camera['path'],allow_pickle=False) as z:
      times=z['timestamps'].copy();L=len(times)
     if len(m['source_frame_ids'])!=L:raise ValueError('Source-frame count mismatch')
     variants={}
     for v in spec['variants']:
      body=folder/(v+'_body.npz')
      if sha(str(body))!=d['variants'][v]['body_sha256']:raise ValueError('Prediction SHA differs')
      with np.load(body,allow_pickle=False) as z:
       vertices=z['vertices_world'];ids=z['frame_ids'];pt=z['timestamps'];faces=z['faces']
       if vertices.shape not in [(L,6890,3),(L,10475,3)] or not np.isfinite(vertices).all():raise ValueError('Invalid complete native prediction')
       if not np.array_equal(ids,np.arange(L)) or not np.array_equal(pt,times):raise ValueError('Local prediction-frame/timestamp mismatch')
       topology='smpl6890' if vertices.shape[1]==6890 else 'smplx10475'
       if faces.ndim!=2 or faces.shape[1]!=3 or faces.max()>=vertices.shape[1]:raise ValueError('Invalid native faces')
       variants[v]=dict(body=ref(body),topology=topology,frames=L,local_frame_ids=ids.tolist(),
           finite_complete_vertices=True,source_frame_mapping='local_frame_ids index source_frame_ids')
     if method in ['wham','cycleadapt']:
      g=OLD/'gvhmr_emdb_v1'/case['id']/'GVHMR'
      for field,filename in [('shared_track_sha256','bbx.pt'),('shared_keypoints_sha256','vitpose.pt')]:
       if d[field]!=sha(str(g/filename)):raise ValueError('Shared 2D track binding differs')
      r['shared_track']=ref(g/'bbx.pt');r['shared_keypoints']=ref(g/'vitpose.pt')
     r.update(status='ready_for_re_evaluation',variants=variants,original_method_description=d['method'],
         original_labels_read=False,predictions_sealed=True,new_GT_read=False,root_frozen_to_DuoMo=False,
         reused_filename_note='TTT file is exporter compatibility only for WHAM/GVHMR; CycleAdapt TTT is native adaptation')
    except Exception as e:
     r['reasons'].append(type(e).__name__+': '+str(e))
    rows.append(r)
    if len(rows)%30==0:
     write(out/'progress.json',dict(completed=len(rows),expected=630,status_counts=dict(collections.Counter(x['status'] for x in rows))))
     print('AUDIT',len(rows),r['method'],r['case'],r['status'],flush=True)
 manifest=dict(schema_version='paper_external_baseline_reuse_v1',complete=True,prediction_seal_before_evaluation=True,
     source_script=ref(Path(__file__)),root_plan=ref(RUN/'plan.json'),case_binding_supplement=ref(supplement_path),expected_cases_per_method=210,expected_methods=3,
     labels_read=False,all_outputs_referenced_without_copy=True,entries=rows,
     counts={method:dict(collections.Counter(x['status'] for x in rows if x['method']==method)) for method in specs},
     evaluation_requirement='Re-evaluate all ready native predictions with the new common metric, including complete SMPL-X to SMPL mapping for GVHMR; do not reuse historical scalar metrics',
     known_camera_custom_120_frame_chunk_protocol=True,official_complete_sequence_benchmark=False)
 write(out/'reuse_manifest.json',manifest);print(json.dumps(manifest['counts'],sort_keys=True),flush=True)
if __name__=='__main__':main()
