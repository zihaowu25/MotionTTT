"""Seal new-source numerical inputs before any GT evaluation; keep unavailable conditions."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import paper_eval_tracked_bridge as b
OUT=b.OUT/'formal';DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_paper_new_sources_20261029')
def seal(prototype=None):
 jobs=b.read(OUT/'jobs.json');rows=[]
 for job in jobs['jobs']:
  if prototype and job['name']!=prototype:continue
  dp=OUT/'duomo_inputs'/job['name']/'receipt.json';gp=OUT/'genmo_inputs'/job['name']/'receipt.json'
  if not dp.exists() or not gp.exists():continue
  d,g=b.read(dp),b.read(gp)
  assert d.get('complete',True) and d['labels_read'] is False and g['labels_read'] is False
  binding={}
  for bone,r,p in [('duomo',d,dp),('genmo',g,gp)]:
   bb=dict(receipt=b.ref(p),status=r['status'])
   if r['status'] in ['ready','fallback']:
    if bone=='duomo':bb.update(bank=r['bank'],cache=r['cache'],supports=r['supports'])
    else:bb.update(episode=dict(path=r['episode'],sha256=r['episode_sha256']),supports=r['support'])
    for key in ['bank','cache','episode']:
     if key in bb:assert b.sha(bb[key]['path'])==bb[key]['sha256']
   binding[bone]=bb
  for key in ['deployment_mask','observations']:
   if key in d:binding[key]=d[key];assert b.sha(d[key]['path'])==d[key]['sha256']
  c=job['source_case'];lp=DATA/'labels'/(c+'.npz');fp=DATA/'full_labels'/(c+'.npz');cp=DATA/'camera'/(c+'.npz')
  binding['labels']=dict(sparse=b.ref(lp),full=b.ref(fp),full_receipt=b.ref(fp.with_suffix('.json')))
  binding['camera']=b.ref(cp)
  with np.load(cp,allow_pickle=False) as z:
   ids=z['frame_ids'].tolist();times=z['timestamps'].tolist();shape=[int(z['image_size'][0,1]),int(z['image_size'][0,0]),3]
  binding['source_rgb_video']=dict(**job['source']['video'],source_frame_ids=ids,source_timestamps=times,decoded_frame_shape=shape,
      actual_frame_count=len(ids),frame_ids_are_video_not_motion_indices=True)
  case={k:job[k] for k in ['name','id','dataset','panel','split','scope','source_case','source_group','subject','source_motion_id','recording_id','part']}
  case.update(deployment_part_id=job['part_id'],deployment_seconds=job['duration'],input_status={x:binding[x]['status'] for x in ['duomo','genmo']},
      frame_ids=ids,frames=len(ids),bindings=binding,protocol=b.ref(OUT/'protocol.json'),job_manifest=b.ref(OUT/'jobs.json'),
      source_correspondence_review=b.ref(b.OUT/'projection'/c/'review.json'),
      body_model_official_identity_verified=False,backbone_pretraining_overlap_verified=False)
  path=OUT/'cases'/(job['name']+'.json')
  if path.exists():
   if b.read(path)!=case:raise ValueError('Sealed fresh numerical input changed')
  else:b.write(path,case)
  rows.append(dict(name=job['name'],id=job['id'],dataset='bedlam',path=str(path),sha256=b.sha(path),source_group=job['source_group'],
      duomo_status=d['status'],genmo_status=g['status']))
 value=dict(schema='paper_evaluation_sealed_case_index_v1',complete=len(rows)==84,prototype_only=bool(prototype),expected=84,actual=len(rows),
    source_groups=7,sources=7,source_RGB_frames=837,cases=rows,protocol=b.ref(OUT/'protocol.json'),job_manifest=b.ref(OUT/'jobs.json'),
    materialization=b.ref(DATA/'manifests/materialization.json'),source_script=b.ref(__file__),no_GT_in_online_inputs=True,
    no_reconstruction_score_selection=True,official_benchmark=False,panel='prospective_new_sources')
 path=OUT/('prototype_panel.json' if prototype else 'panel.json');b.write(path,value);print('SEALED_NEW_SOURCES',len(rows),str(path))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prototype');a=p.parse_args();seal(a.prototype)

