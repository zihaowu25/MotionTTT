"""Train-only, label-free O1 strength calibration against one-step frozen-basis TTT.

Calibration matches median deployment output RMS. It does not select an O1 rate
using hidden-body labels or development performance. Failures remain in records.
"""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','run','summarize']);p.add_argument('--run-id',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args()
 if not 0<=x.rank<x.workers:raise ValueError('Invalid shard')
 os.environ['MOTIONTTT_POSE_RUN']=x.run_id
 import motionttt.data.clip_dataset as clips
 def forbidden(*args,**kwargs):raise RuntimeError('Body-label loader forbidden during state calibration')
 clips.load_motion_labels=forbidden
 from motionttt.pose_recovery.runtime import OUT,gate,write,rows,adapter,config
 gate();folder=OUT/'diagnostics/state_control_calibration_v1';path=folder/'plan.json'
 if x.stage=='plan':
  if path.exists():raise FileExistsError('Calibration plan immutable')
  selection=OUT/'diagnostics/gradient_transfer_v2/plan.json';ids=json.loads(selection.read_text())['condition_ids']
  write(path,dict(condition_ids=ids,selection_sha256=sha256_file(selection),selection='Reuse SHA-selected historical training diagnostic cases; retain unavailable conditions',rates=[.001,.01,.1,1.,10.,100.],budget_steps=[3,10,25],criterion='Choose rate whose median nonzero one-step output RMS is closest in log space to median frozen-basis one-step TTT output RMS on common constructible training cases; ties lower rate',reference='fixed_similarity',body_labels_read=False,plan_sha256=sha256_file(OUT/'plan.json'),index_sha256=sha256_file(OUT/'episode_index.json'),script_sha256=sha256_file(Path(__file__))));print('planned state calibration',len(ids));return
 selected=json.loads(path.read_text());assert selected['script_sha256']==sha256_file(Path(__file__)) and selected['plan_sha256']==sha256_file(OUT/'plan.json') and selected['index_sha256']==sha256_file(OUT/'episode_index.json')
 if x.stage=='summarize':
  records=[json.loads((folder/'records'/(i+'.json')).read_text()) for i in selected['condition_ids']]
  assert all(r['binding']['selection_sha256']==sha256_file(path) and r['labels_read'] is False for r in records)
  common=[r for r in records if r['status']=='complete' and r['TTT_rms_m']>0 and all(r['state_rms_m'][str(v)]>0 for v in selected['rates'])]
  if not common:raise RuntimeError('No valid common calibration cases')
  target=float(np.median([r['TTT_rms_m'] for r in common]));values={str(v):float(np.median([r['state_rms_m'][str(v)] for r in common])) for v in selected['rates']}
  rate=min(selected['rates'],key=lambda v:(abs(np.log(values[str(v)]/target)),v))
  result=dict(complete=True,lr=rate,steps=selected['budget_steps'],TTT_median_rms_m=target,state_median_rms_m=values,total_conditions=len(records),common_conditions=len(common),condition_ids=[r['id'] for r in common],unavailable=[dict(id=r['id'],status=r['status'],reason=r.get('reason')) for r in records if r['status']!='complete'],labels_read=False,development_scores_read=False,selection_sha256=sha256_file(path),record_sha256={r['id']:sha256_file(folder/'records'/(r['id']+'.json')) for r in records})
  out=folder/'locked_config.json'
  if out.exists():assert json.loads(out.read_text())==result
  else:write(out,result)
  print('locked training-only O1 rate',rate,'common cases',len(common));return
 from motionttt.ttt.inputs import load_inputs
 from motionttt.ttt.sampling import decode_fixed_root
 from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry
 from motionttt.pose_recovery.engine import adapt
 a=adapter();lookup={r['job']['id']:r for r in rows('historical',True)};cfg=dict(config('similarity_historical',11,1),inner_steps=1)
 for ident in selected['condition_ids'][x.rank::x.workers]:
  row=lookup[ident];dest=folder/'records'/(ident+'.json');binding=dict(selection_sha256=sha256_file(path),bank_sha256=row.get('bank_sha256'),cache_sha256=row.get('cache_sha256'))
  if dest.exists():assert json.loads(dest.read_text())['binding']==binding;continue
  record=dict(id=ident,source_group=row['job']['source_group'],split='train',labels_read=False,body_label_loader_disabled=True,binding=binding,status='unavailable')
  if row['status']=='input_failure':write(dest,dict(record,reason=row['reason']));continue
  begin=time.perf_counter();ep,cache=load_inputs(row);assert ep.labels is None
  try:
   state=a.sample(cache['final']['batch'],a.initial_weight()).detach();base=decode_fixed_root(a,cache['final'],state)
   error=float((base.mesh_world-cache['final']['baseline_mesh']).abs().max());assert error<1e-5
   weight,trace=adapt(a,cache,ep,cfg);ttt,_=a.generate(cache['final'],weight)
   target=float((ttt.centered_mesh-base.centered_mesh).square().mean().sqrt());assert torch.equal(ttt.root_world,base.root_world)
   pose=state[...,:-3].clone().requires_grad_(True);velocity=state[...,-3:]
   pred=decode_fixed_root(a,cache['final'],torch.cat([pose,velocity],-1));loss,_=recovery_residual(pred,ep.targets,torch.zeros_like(ep.O),ep.O,'full2d');grad=torch.autograd.grad(loss,pose)[0].detach()
   if not torch.isfinite(grad).all():raise FloatingPointError('Nonfinite state gradient')
   values={}
   for rate in selected['rates']:
    result=decode_fixed_root(a,cache['final'],torch.cat([pose.detach()-rate*grad,velocity],-1))
    if not torch.isfinite(result.mesh_world).all():raise FloatingPointError('Nonfinite calibration output')
    assert torch.equal(result.root_world,base.root_world);values[str(rate)]=float((result.centered_mesh-base.centered_mesh).square().mean().sqrt())
   record.update(status='complete',TTT_rms_m=target,state_rms_m=values,TTT_inner_trace=trace,state_gradient_norm=float(grad.norm()),zero_step_max_error_m=error,seconds=time.perf_counter()-begin)
  except InvalidObservationGeometry as exc:record.update(status='no_support',reason=str(exc),seconds=time.perf_counter()-begin)
  write(dest,record);print('state calibration',ident,record['status'],flush=True)
 a.close()
if __name__=='__main__':main()
