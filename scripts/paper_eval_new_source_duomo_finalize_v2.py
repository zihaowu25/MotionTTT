"""Native DuoMo episode finalization on actual saved tracked RGB evidence.

Preserves the original Episode O\M permission contract. Fresh unavailable
measurements stay exactly zero confidence and never enter native guidance.
"""
from pathlib import Path
import argparse,ast,dataclasses,hashlib,inspect,sys,textwrap
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np,torch
import paper_eval_new_source_duomo as base
from motionttt.contracts import Episode,MotionProposal,MaskedTask,RecoveryTask,RecoveryTargets
from motionttt.observations.corruption import permitted_context
from motionttt.observations.raster_occlusion import points_in_raster,load_mask
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.experiments.gem.inference import forbid_labels
class Builder(base.Builder):
 def extract(self,job,raw,cal,association,allowed,raster,role,folder):
  rp=folder/(role+'_frontend_receipt.json');op=folder/(role+'_observations.npz');request=folder/(role+'_CPU_request.json')
  if not rp.exists():return super().extract(job,raw,cal,association,allowed,raster,role,folder)
  record=base.read(rp);q=base.read(request);uv,am=base.tracked.checked_association(association,len(raw));rgb=raw.copy();rgb[raster]=0
  assert base.sha(op)==record['observations']['sha256']
  assert q['masked_RGB_sha256']==hashlib.sha256(rgb.tobytes()).hexdigest()
  assert q['raster_sha256']==base.mask_digest(raster)
  assert q['permitted_uv_sha256']==base.tracked.array_sha(uv) and q['allowed_hint_sha256']==base.tracked.array_sha(am)
  assert q['calibration_allowed_sha256']==base.tracked.array_sha(allowed.numpy())
  assert q['source_script_sha256']==base.sha(base.__file__) and q['tracked_source_sha256']==base.sha(base.tracked.__file__)
  obs=load_observation_bundle(op);assert obs.frame_valid.all() and len(obs.frame_ids)==len(raw)
  return obs,base.ref(op),base.ref(rp)
 def native(self,obs,allowed,seed,key):
  observed=obs.reliable_visible.clone();positive=obs.confidence>0
  assert not torch.any(positive&~observed)
  # O\M permits still-legal VD targets to act as recovery anchors. Fresh
  # missing detections/measurements remain zero UV/conf; no trust is invented.
  permitted=dataclasses.replace(obs,reliable_visible=allowed.clone())
  context=permitted_context(permitted,allowed,'rgb_local_occlusion')
  assert torch.equal(context.confidence>0,positive&allowed)
  return super().native(permitted,allowed,seed,key)

def case_function():
 source=textwrap.dedent(inspect.getsource(base.Builder.case))
 assert source.count('ap=ap & fresh.reliable_visible')==1
 source='\n'.join(line for line in source.splitlines() if line.strip()!='ap=ap & fresh.reliable_visible')+'\n'
 assert 'self.native(fresh,ap,' in source
 source=source.replace('self.native(fresh,ap,','self.native(fresh,O & ~M,')
 source=source.replace('anchor_mask_sha256=tracked.array_sha(ap.numpy())','anchor_mask_sha256=tracked.array_sha((O & ~M).numpy()),association_hint_mask_sha256=tracked.array_sha(ap.numpy())')
 source=source.replace('wrapper=ref(tracked.__file__),canonical_camera=', 'wrapper=ref(tracked.__file__),frozen_builder=ref(base_builder_source),canonical_camera=')
 ns=dict(vars(base));ns['__file__']=__file__;ns['base_builder_source']=base.__file__
 exec(compile(source,str(Path(__file__))+'[explicit_native_episode_permissions]', 'exec'),ns)
 return ns['case'],dict(frozen_source=base.ref(base.__file__),wrapper_source=base.ref(__file__),
   native_permission_semantics_references={p:base.sha(ROOT/p) for p in ['scripts/prepare_paper_ttt.py','scripts/ttt_support_prepare.py','motionttt/contracts.py','motionttt/observations/corruption.py']},
   transformed_case_AST_sha256=hashlib.sha256(ast.dump(ast.parse(source),include_attributes=False).encode()).hexdigest(),
   changes=['Episode task allowed exactlyO minusM; RGB association hint retainsadditionalpixelmargin','Native guidance uses onlyactualpositiveconfidence observations; missingfreshvaluesremainzero','All RGB frontend outputs are reused onlyafter exact pixel/raster/association/source/calibration-SHA checks'])
Builder.case,CASE_AUDIT=case_function()
def cpu_audit():
 b=Builder();j=b.jobs['jobs'][0];F=base.OUT/'duomo_inputs'/j['name'];deployed=load_observation_bundle(F/'deployment_observations.npz');O=deployed.reliable_visible
 proposal=MotionProposal.from_world_mesh(torch.zeros(len(O),595,3),deployed.root_weights)
 final=MaskedTask(proposal,permitted_context(deployed,O,'rgb_local_occlusion'),'CPU_maths_contract_not_prediction','rgb_local_occlusion')
 supports=[];records=[]
 for i in range(2):
  obs=load_observation_bundle(F/('support'+str(i)+'_observations.npz'));S=load_mask(F/f'support_{i}.npz');M=O&points_in_raster(deployed.uv,S)
  allowed=O&~M;before=obs.confidence>0;permitted=dataclasses.replace(obs,reliable_visible=allowed)
  context=permitted_context(permitted,allowed,'rgb_local_occlusion');assert torch.equal(context.confidence>0,before&allowed)
  assert not torch.any(context.allowed&M);task=MaskedTask(proposal,context,'CPU_maths_contract_not_prediction','rgb_local_occlusion')
  supports.append(RecoveryTask(task,M));records.append(dict(support=i,actual_saved_fresh_positive_points=int(before.sum()),native_positive_points=int((context.confidence>0).sum()),permitted_anchor_indices=int(allowed.sum()),target_count=int(M.sum()),positive_confidence_never_increased=True,target_mask_not_expanded=True))
 ep=Episode(supports,final,final,RecoveryTargets.from_observations(deployed),~O,O,torch.zeros_like(O),None).validate()
 assert not torch.cuda.is_initialized();base.write(base.OUT/'preflight/native_episode_contract_v2.json',dict(complete=True,source_audit=CASE_AUDIT,actual_saved119_frame_RGB_observations_used=True,records=records,Episode_mask_closure_valid=True,GT_read=False,CUDA_initialized=False,proposal_is_math_only_contract_fixture=True,no_paper_prediction_generated=True))
 print('FULL_ACTUAL_CONTEXT_AND_EPISODE_CPU_AUDIT_PASSED',records,flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-audit',action='store_true');p.add_argument('--case',default='u001_bedlam_arm');p.add_argument('--all',action='store_true');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
 torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
 if a.cpu_audit:cpu_audit();return
 b=Builder();jobs=b.jobs['jobs'] if a.all else [j for j in b.jobs['jobs'] if j['name']==a.case];jobs=jobs[a.rank::a.workers];torch.cuda.reset_peak_memory_stats()
 with forbid_labels():
  for j in jobs:b.case(j)
 if b.runtime is not None:b.runtime.frozen_check()
 base.write(base.OUT/'duomo_worker_receipts'/('finalize_v2_'+a.case+'.json' if not a.all else 'finalize_v2_rank'+str(a.rank)+'.json'),dict(complete=True,cases=[x['name'] for x in jobs],source_audit=CASE_AUDIT,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),labels_read=False))
if __name__=='__main__':main()

