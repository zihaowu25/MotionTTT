"""Offline metrics from already sealed predictions; never called by inference."""
from pathlib import Path
import sys,json,argparse,itertools
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,gate,write
from paper_unavailable import unavailable,na_metrics
from motionttt.runtime import sha256_file
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster

def evaluate():
 gate();rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']!='train'];labels=json.loads((OUT/'offline_labels.json').read_text());records=[]
 for row in rows:
  dest=OUT/'predictions'/row['job']['id'];receipt=json.loads((dest/'receipt.json').read_text());assert receipt['complete'] and receipt['labels_read'] is False
  if unavailable(row):
   assert receipt['input_unavailable'];records.append({'id':row['job']['id'],'source_group':row['job']['source_group'],'split':row['job']['split'],'part':row['job']['part'],'input_unavailable':True,'reason':row['reason'],'metrics':na_metrics(receipt['variants']),'prediction_receipt_sha256':sha256_file(dest/'receipt.json'),'labels_loaded_after_prediction_seal':False});continue
  assert all(sha256_file(dest/(k+'.npz'))==v['sha256'] for k,v in receipt['variants'].items())
  ep,_=load_episode_bank(row['bank']);label=labels[row['job']['row']['candidate_id']];assert sha256_file(label['labels'])==label['labels_sha256'];lab=load_motion_labels(label['labels'],ep.targets.frame_ids)
  valid=lab.label_valid&ep.targets.frame_valid[:,None];gt=(lab.mesh_world-lab.root_world[:,None]).numpy();uv,_,legal=project_world(lab.mesh_world,ep.targets)
  hidden=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&valid;visible=ep.O&valid
  record={'id':row['job']['id'],'source_group':row['job']['source_group'],'split':row['job']['split'],'part':row['job']['part'],'domain':'known-camera synthetic local erasure; prospective sealed source split' if row['job']['split']=='sealed_test' else 'known-camera synthetic local erasure, development only','metrics':{},'prediction_receipt_sha256':sha256_file(dest/'receipt.json'),'labels_loaded_after_prediction_seal':True}
  roots=[]
  for name,metadata in receipt['variants'].items():
   with np.load(dest/(name+'.npz'),allow_pickle=False) as z:
    assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy());mesh=z['centered_mesh'];root=z['root_world'];world=z['mesh_world'];roots.append(root)
   error=np.linalg.norm(mesh-gt,axis=-1)*1000;worlderr=np.linalg.norm(world-lab.mesh_world.numpy(),axis=-1)*1000
   metric={k:float(error[m.numpy()].mean()) if m.any() else None for k,m in [('hidden_pve_mm',hidden),('visible_pve_mm',visible),('all_pve_mm',valid)]};metric.update(hidden_points=int(hidden.sum()),visible_points=int(visible.sum()),valid_points=int(valid.sum()),world_pve_mm=float(worlderr[valid.numpy()].mean()),root_error_mm=float(np.linalg.norm(root-lab.root_world.numpy(),axis=-1)[lab.root_valid.numpy()].mean()*1000),prediction_status=metadata['status'],online_seconds=metadata['seconds'])
   dt=np.diff(ep.targets.timestamps.numpy());speed=(np.diff(mesh,axis=0)-np.diff(gt,axis=0))/dt[:,None,None];vm=valid[1:]&valid[:-1];metric['velocity_error_mm_s']=float(np.linalg.norm(speed,axis=-1)[vm.numpy()].mean()*1000) if vm.any() else None
   record['metrics'][name]=metric
  assert all(np.array_equal(roots[0],root) for root in roots[1:]),'Methods have different frozen roots';records.append(record)
 write(OUT/'evaluation/records.json',records);summary={}
 names=sorted(records[0]['metrics'])
 for name in names:
  for reference in ['B0','T2']:
   groups={};visible={}
   for r in records:
    x=r['metrics'][reference]['hidden_pve_mm'];y=r['metrics'][name]['hidden_pve_mm']
    if x is not None and y is not None:groups.setdefault(r['source_group'],[]).append(x-y)
    x=r['metrics'][reference]['visible_pve_mm'];y=r['metrics'][name]['visible_pve_mm']
    if x is not None and y is not None:visible.setdefault(r['source_group'],[]).append(x-y)
   values=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261005);ci=np.quantile(rng.choice(values,(10000,len(values))).mean(1),[.025,.975]) if len(values) else [None,None]
   if len(values)<=16:signs=np.array(list(itertools.product([-1,1],repeat=len(values))))
   else:signs=rng.choice([-1,1],(10000,len(values)))
   if len(values):
    null=(signs*values).mean(1);hits=np.sum(abs(null)>=abs(values.mean()));p=float(hits/len(null) if len(values)<=16 else (hits+1)/(len(null)+1))
   else:p=None
   summary[name+'_vs_'+reference]={'gain_mm_source_equal':float(values.mean()) if len(values) else None,'source_bootstrap95_mm':list(ci),'source_count':len(values),'positive_sources':int((values>0).sum()),'paired_sign_permutation_p':p,'visible_gain_mm':float(np.mean([np.mean(v) for v in visible.values()])) if visible else None,'source_gains':{k:float(np.mean(v)) for k,v in groups.items()}}
 primary=['M0_vs_B0','M0_vs_T2'];ordered=sorted([k for k in primary if summary[k]['paired_sign_permutation_p'] is not None],key=lambda k:summary[k]['paired_sign_permutation_p']);last=0
 for i,k in enumerate(ordered):
  last=max(last,min(1.,(len(ordered)-i)*summary[k]['paired_sign_permutation_p']));summary[k]['holm_adjusted_p']=last
 write(OUT/'evaluation/summary.json',{'formal_sealed_test':False,'conditions':len(records),'unavailable_conditions':sum(r.get('input_unavailable',False) for r in records),'comparisons':summary,'NA_conditions':{name:sum(r['metrics'][name]['hidden_pve_mm'] is None for r in records) for name in names},'fallback_conditions':{name:sum(r['metrics'][name]['prediction_status']=='fallback' for r in records) for name in names},'scope':'development regression; new sealed/real sources need independent completion'});print(json.dumps({k:summary[k] for k in primary},indent=2))
if __name__=='__main__':evaluate()
