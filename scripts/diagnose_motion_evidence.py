"""Offline decomposition of visible-support pseudo motion; no updates."""
from pathlib import Path
import sys,json,argparse,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_recovery,run_transfer_coverage as c
import diagnose_sampler_capacity as cap
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
OUT=ROOT/'assets/diagnostics/motion_evidence_v10'
DOC=ROOT/'skills/plan/045_20261005_motion_evidence_protocol.md'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows():return c.train_rows('motion40')+cap.rows()
def plan():
 c.review_gate();OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'plan.json').write_text(json.dumps(dict(source_sha256=sha(__file__),document_sha256=sha(DOC),parent_index_sha256=sha(c.OUT/'episode_index.json'),condition_ids=[r['job']['id'] for r in rows()],labels_used_for_offline_diagnostic=True,deployable=False,formal_test_accessed=False,lags=[1,5,10]),indent=2))
def evaluate():
 p=json.loads((OUT/'plan.json').read_text());assert p['source_sha256']==sha(__file__) and p['document_sha256']==sha(DOC) and p['parent_index_sha256']==sha(c.OUT/'episode_index.json');records=[]
 for r in rows():
  assert sha(r['path'])==r['sha256'];ep,_=load_episode_bank(r['path'],expected_metadata=r['metadata']);row=r['job']['row'];assert sha(row['labels'])==row['labels_sha256'];obs=load_observation_bundle(row['observations']);lab=load_motion_labels(row['labels'],obs.frame_ids);gt=(lab.mesh_world-lab.root_world[:,None]).numpy().astype(np.float64);teacher=ep.final_task.proposal.centered_mesh.numpy().astype(np.float64);valid=(lab.label_valid&ep.targets.frame_valid[:,None]).numpy();supports=[]
  assert np.isfinite(teacher).all() and ep.labels is None
  for sup in ep.support:
   mask=sup.target_mask.numpy()&valid;assert mask.any();student=sup.task.proposal.centered_mesh.numpy().astype(np.float64);err=teacher-gt;den=mask.sum(0);bias=(err*mask[:,:,None]).sum(0)/np.maximum(1,den[:,None]);res=err-bias[None];rec={'target_points':int(mask.sum()),'teacher_pose_pve_mm':float(np.linalg.norm(err,axis=-1)[mask].mean()*1000),'student_pose_pve_mm':float(np.linalg.norm(student-gt,axis=-1)[mask].mean()*1000),'teacher_after_GT_per_point_bias_removal_mm':float(np.linalg.norm(res,axis=-1)[mask].mean()*1000),'lag':{}}
   for lag in p['lags']:
    pair=mask[:-lag]&mask[lag:]
    if not pair.any():rec['lag'][str(lag)]={'pairs':0,'available':False};continue
    motion=gt[lag:]-gt[:-lag];tm=teacher[lag:]-teacher[:-lag];sm=student[lag:]-student[:-lag];amp=np.linalg.norm(motion,axis=-1)[pair].mean()*1000;te=np.linalg.norm(tm-motion,axis=-1)[pair].mean()*1000
    rec['lag'][str(lag)]={'pairs':int(pair.sum()),'available':True,'GT_motion_mm':float(amp),'teacher_error_mm':float(te),'student_error_mm':float(np.linalg.norm(sm-motion,axis=-1)[pair].mean()*1000),'teacher_vs_zero_motion_gain_mm':float(amp-te),'relative_motion_error':float(te/max(amp,1e-8))}
   supports.append(rec)
  records.append(dict(id=r['job']['id'],split=r['job']['split'],source_group=r['job']['source_group'],supports=supports,bank_sha256=r['sha256'],labels_sha256=row['labels_sha256']))
 (OUT/'records.json').write_text(json.dumps(records,indent=2));summary={}
 for split in ['train','validation']:
  groups={}
  for rec in records:
   if rec['split']==split:groups.setdefault(rec['source_group'],[]).extend(rec['supports'])
  metrics=['teacher_pose_pve_mm','student_pose_pve_mm','teacher_after_GT_per_point_bias_removal_mm'];result={'sources':len(groups),'conditions':sum(r['split']==split for r in records)}
  for key in metrics:result[key]=float(np.mean([np.mean([r[key] for r in rr]) for rr in groups.values()]))
  result['lag']={}
  for lag in p['lags']:
   available={g:[r for r in rr if r['lag'][str(lag)]['pairs']>0] for g,rr in groups.items()};available={g:rr for g,rr in available.items() if rr};keys=['GT_motion_mm','teacher_error_mm','student_error_mm','teacher_vs_zero_motion_gain_mm','relative_motion_error'];vals={key:np.array([np.mean([r['lag'][str(lag)][key] for r in rr]) for rr in available.values()]) for key in keys};gain=vals['teacher_vs_zero_motion_gain_mm'];ci=np.quantile(np.random.default_rng(20261005).choice(gain,(10000,len(gain))).mean(1),[.025,.975]);result['lag'][str(lag)]={**{k:float(v.mean()) for k,v in vals.items()},'available_sources':len(available),'unavailable_supports':sum(r['lag'][str(lag)]['pairs']==0 for rr in groups.values() for r in rr),'gain_source_bootstrap95_mm':ci.tolist(),'positive_sources':int((gain>0).sum())}
  summary[split]=result
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','evaluate']);x=p.parse_args();{'plan':plan,'evaluate':evaluate}[x.mode]()
