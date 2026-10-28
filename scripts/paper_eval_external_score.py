"""Seal and independently score reusable native EMDB baselines for paper tables.

Conversion never opens GT. Scoring is a separate invocation after every requested
prediction has a closed conversion state. Historical arrays remain untouched.
"""
from pathlib import Path
import argparse,collections,functools,hashlib,json,os,shutil,sys,time,zipfile,io
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
from motionttt.evaluation.paper_protocol import read,write,sha,smpl_geometry,map_points,score_file,load_bound
RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1'
OUT=RUN/'external_baselines'
REUSE=RUN/'data/external_baselines/reuse_manifest.json'
SUPPLEMENT=RUN/'data/case_binding_supplement_v1.json'
def ref(p):return dict(path=str(p),sha256=sha(p))
def expected():
 d=read(REUSE)
 if not d.get('complete') or d.get('labels_read') is not False:raise ValueError('Reuse audit incomplete')
 if sum(d['counts'][m].get('ready_for_re_evaluation',0) for m in ['wham','gvhmr','cycleadapt'])!=627:raise ValueError('Unexpected candidate reuse denominator; inspect explicitly')
 if len(d['entries'])!=630:raise ValueError('All630 expected method/case states must be retained')
 return d
def source_binding():
 return dict(reuse_manifest=ref(REUSE),supplement=ref(SUPPLEMENT),source_script=ref(Path(__file__)))
def config(row):
 return dict(method='Frozen '+row['method'].upper() if row['method']!='cycleadapt' else 'Native CycleAdapt',
     basis_type='native_external_system',train_seed=None,N=0,K=0,sampling_steps=None,
     panel='EMDB_known_camera_chunks_external_custom',variant='native',published_weight_state=0,
     loss_state=0,support_loss=None,actual_updates=0 if row['method']!='cycleadapt' else None,
     adaptation_description='zero parameter updates' if row['method']!='cycleadapt' else 'native HMR/MD cycles0..12, per-chunk reset')
def output_paths(row):
 folder=OUT/'predictions'/row['method']/row['case']
 return folder/'native.npz',folder/'native.json'
def seal():
 from motionttt.experiments.gem.inference import forbid_labels
 binding=source_binding();rows=[];begin=time.monotonic()
 with forbid_labels():
  mapping,reg,geometry=smpl_geometry()
  for row in expected()['entries']:
   target,side=output_paths(row);target.parent.mkdir(parents=True,exist_ok=True)
   b=dict(binding,old_case=row['case_descriptor'],method=row['method'],case=row['case'],
          native_source_receipt=row.get('receipt'),source_body=row.get('variants',{}).get('TTT',{}).get('body'))
   if side.exists():
    d=read(side)
    if d['binding']!=b:raise ValueError('External conversion binding differs; explicit migration required')
    if d['status']=='ready' and sha(target)!=d['prediction_sha256']:raise ValueError('Sealed external prediction changed')
    rows.append(dict(case=row['case'],method=row['method'],prediction=str(target),receipt=ref(side),status=d['status']));continue
   if row['status']!='ready_for_re_evaluation':
    d=dict(complete=True,status='native_prediction_unavailable',labels_read_online=False,
       configuration_id='external_'+row['method']+'_native',config=config(row),binding=b,
       failure_reason=row['reasons'],historical_prediction_missing=True,frame_selection_by_GT=False)
   else:
    original=Path(row['variants']['TTT']['body']['path'])
    if sha(original)!=row['variants']['TTT']['body']['sha256']:raise ValueError('Source prediction changed')
    with np.load(original,allow_pickle=False) as z:
     vertices=z['vertices_world']
     ids=z['frame_ids'];times=z['timestamps']
     if not np.array_equal(ids,np.arange(len(row['source_frame_ids']))):raise ValueError('Native local source frame identity differs')
     with np.load(row['camera']['path'],allow_pickle=False) as c:
      if not np.array_equal(times,c['timestamps']):raise ValueError('Native timestamp/camera spacing differs')
     points=map_points(vertices,mapping) if vertices.shape[1]==10475 else vertices.astype(np.float64)
     joints=map_points(points,reg);root=(joints[:,1]+joints[:,2])/2
     if not np.isfinite(root).all():raise ValueError('Nonfinite derived pelvis')
    temp=target.with_suffix('.npz.partial')
    shutil.copyfile(original,temp)
    buffer=io.BytesIO();np.lib.format.write_array(buffer,root.astype(np.float64),allow_pickle=False)
    with zipfile.ZipFile(temp,'a',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('root_world.npy',buffer.getvalue())
    temp.replace(target)
    with np.load(target,allow_pickle=False) as z:
     for key in ['vertices_world','frame_ids','timestamps']:
      with np.load(original,allow_pickle=False) as old:
       if not np.array_equal(z[key],old[key]):raise ValueError('Conversion modified native prediction')
    d=dict(complete=True,status='ready',labels_read_online=False,prediction_sha256=sha(target),
       configuration_id='external_'+row['method']+'_native',config=config(row),binding=b,
       geometry=geometry,root_world_definition='prediction-only common SMPL hip midpoint',
       vertices_modified=False,original_native_file_unchanged=True,
       source_frame_ids=row['source_frame_ids'],ownership_local_frames=row['ownership_local_frames'],
       local_to_absolute_mapping_verified=True,native_local_frame_ids_preserved=True,
       model_checkpoints=row['model_checkpoints'],source_commit=row['source_commit'],
       known_camera=True,root_frozen_to_DuoMo=False,official_end_to_end_benchmark=False,
       external_system_configuration=row['original_method_description'],frame_selection_by_GT=False)
   write(side,d);rows.append(dict(case=row['case'],method=row['method'],prediction=str(target),receipt=ref(side),status=d['status']))
   if len(rows)%30==0:print('SEALED',len(rows),flush=True)
 write(OUT/'seal_manifest.json',dict(complete=True,stage='prediction_sealed',binding=binding,entries=rows,
    expected=630,actual=len(rows),labels_read=False,status_counts=dict(collections.Counter(x['status'] for x in rows)),seconds=time.monotonic()-begin))
 print('SEAL_COMPLETE',len(rows),round(time.monotonic()-begin,1),flush=True)
def score_paths(row):
 return OUT/'scores'/row['method']/(row['case']+'.json')
def check_seal():
 p=OUT/'seal_manifest.json';d=read(p)
 if not d.get('complete') or d['binding']!=source_binding() or len(d['entries'])!=630:raise ValueError('Every630 expected prediction state must be closed before GT scoring')
 return d
def audit():
 check_seal()
 allrows=expected()['entries']
 samples=[next(x for x in allrows if x['method']==m and x['status']=='ready_for_re_evaluation') for m in ['wham','gvhmr']]
 rows=[]
 mapping,reg,geometry=smpl_geometry()
 for row in samples:
  prediction,side=output_paths(row);case_path=row['case_descriptor']['path']
  result=score_file(case_path,prediction,OUT/'preflight'/row['method']/'score.json',row['method'],0,'external_'+row['method']+'_native')
  case=read(case_path);label=case['bindings']['labels']['full'];g=load_bound(label['path'],label['sha256'])
  m=read(row['input_manifest']['path'])
  if not np.array_equal(g['source_frame_ids'],np.asarray(row['source_frame_ids'])):raise ValueError('GT absolute source-frame identity differs from sealed source mapping')
  if g['local_score_frames'].tolist()!=row['ownership_local_frames']:raise ValueError('GT ownership differs from sealed input manifest')
  with np.load(prediction,allow_pickle=False) as z:
   raw=z['vertices_world'].astype(np.float64);times=z['timestamps'];local=z['frame_ids']
  if not np.array_equal(local,np.arange(len(g['source_frame_ids']))):raise ValueError('Local ids no longer map exactly to source')
  if not np.allclose(times-times[0],g['timestamps']-g['timestamps'][0],atol=1e-8,rtol=0):raise ValueError('Time identity differs from GT')
  # Independent float64 dense multiplication for regression and explicit frame loops.
  vertices=np.einsum('nv,tvc->tnc',mapping.toarray(),raw,optimize=True) if raw.shape[1]==10475 else raw
  joints=np.einsum('jv,tvc->tjc',reg.toarray(),vertices,optimize=True)
  gv=g['vertices_world'].astype(np.float64);gj=g['joints_world'].astype(np.float64)
  valid=g['good_frames_mask'].astype(bool);owned=np.zeros(len(valid),bool);owned[g['local_score_frames']]=True
  valid &= owned & np.isfinite(gv).all((1,2)) & np.isfinite(gj).all((1,2))
  ej=[];ev=[]
  for t in np.flatnonzero(valid):
   pc=(joints[t,1]+joints[t,2])*.5;gc=(gj[t,1]+gj[t,2])*.5
   ej.append(float(np.sqrt(np.square((joints[t]-pc)-(gj[t]-gc)).sum(-1)).mean()*1000))
   ev.append(float(np.sqrt(np.square((vertices[t]-pc)-(gv[t]-gc)).sum(-1)).mean()*1000))
  independent=dict(MPJPE_mm=float(np.mean(ej)),MVE_mm=float(np.mean(ev)))
  differences={k:abs(independent[k]-result['metrics'][k]) for k in independent}
  if max(differences.values())>1e-7:raise ValueError('Independent float64 position metric differs')
  rows.append(dict(case=row['case'],method=row['method'],prediction_topology=row['variants']['TTT']['topology'],
       prediction_sha256=sha(prediction),independent_float64=independent,absolute_difference_mm=differences,
       absolute_frame_mapping_and_ownership_verified=True,passed=True))
 write(OUT/'preflight/float64_metric_audit.json',dict(complete=True,seal_manifest=ref(OUT/'seal_manifest.json'),entries=rows,
    both_native_topologies_checked=True,labels_read_only_after_prediction_seal=True))
 print('FLOAT64_AUDIT_COMPLETE',flush=True)
def score(rank,workers):
 check_seal()
 if not (OUT/'preflight/float64_metric_audit.json').exists():raise ValueError('Both topology checks required')
 rows=expected()['entries'][rank::workers];done=collections.Counter()
 try:
  from threadpoolctl import threadpool_limits
  threadpool_limits(limits=1)
 except ImportError:pass
 for row in rows:
  prediction,side=output_paths(row);out=score_paths(row)
  if out.exists():
   old=read(out)
   if old['prediction_receipt_sha256']!=sha(side):raise ValueError('Old scoring points to different immutable seal')
   done[old['status']]+=1;continue
  if row['status']!='ready_for_re_evaluation':
   case=read(row['case_descriptor']['path'])
   result=dict(status='native_prediction_unavailable',case=row['case'],id=row['id'],dataset='emdb',
       backbone=row['method'],configuration_id='external_'+row['method']+'_native',K=0,step=0,
       subject=row['subject'],source_group=row['source_group'],metrics={},framewise={},
       panel='EMDB_known_camera_chunks_external_custom',method=config(row)['method'],
       prediction_receipt_sha256=sha(side),failure_reason=row['reasons'],
       retained_in_expected_denominator=True,labels_read_only_in_this_post_seal_process=False)
   write(out,result)
  else:
   result=score_file(row['case_descriptor']['path'],prediction,out,row['method'],0,'external_'+row['method']+'_native')
  done[result['status']]+=1
  print('SCORED',row['method'],row['case'],result['status'],flush=True)
 write(OUT/f'score_execution_rank{rank}.json',dict(complete=True,rank=rank,workers=workers,total=len(rows),
      counts=dict(done),seal_manifest=ref(OUT/'seal_manifest.json'),source_script=ref(Path(__file__))))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['seal','audit','score'])
 p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
 os.environ['CUDA_VISIBLE_DEVICES']=''
 if a.stage=='seal':seal()
 elif a.stage=='audit':audit()
 else:score(a.rank,a.workers)
