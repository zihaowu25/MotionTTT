"""Offline target-quality and paired-update diagnostics; no deployment updates."""
from pathlib import Path
import json,sys,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from prepare_observation_adaptation import OUT
from run_observation_adaptation import teacher_info,audit_gate
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.workflow import model_from_config
from motionttt.paths import ProjectPaths
from motionttt.training.checkpoint import load_checkpoint

def correlation(a,b):
 if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12:return None
 return float(np.corrcoef(a,b)[0,1])
def paired_ci(values):
 groups={}
 for group,v in values:groups.setdefault(group,[]).append(v)
 a=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261004)
 return {'sources':len(a),'mean_mm':float(a.mean()),'source_bootstrap_95_ci_mm':np.quantile(a[rng.integers(len(a),size=(10000,len(a)))].mean(1),[.025,.975]).tolist(),'per_source_mm':{k:float(np.mean(v)) for k,v in groups.items()}}
def main():
 audit_gate();torch.set_num_threads(2);rows=json.loads((OUT/'episode_index.json').read_text());thr=json.loads((OUT/'teacher_thresholds.json').read_text());cfg=json.loads(d.CONFIG.read_text());model=model_from_config(cfg,ProjectPaths.load(),torch.device('cuda'));load_checkpoint(d.CKPT,model);model.eval();W=model.initial_fast_weights(detach=True);targets=[]
 for r in rows:
  ep,_=load_episode_bank(r['path'],'cuda',r['metadata']);assert ep.labels is None;obs=load_observation_bundle(r['job']['row']['observations']);lab=load_motion_labels(r['job']['row']['labels'],obs.frame_ids).to('cuda');gt=lab.mesh_world-lab.root_world[:,None]
  with torch.no_grad():
   mean,sigma,res,legal=teacher_info(ep,r);S=torch.stack([s.target_mask for s in ep.support]).any(0)&lab.label_valid&legal;F=S&(sigma<=thr['stability_m'])&(res<=thr['projection_normalized']);teacher_err=torch.linalg.vector_norm(mean-gt,dim=-1)*1000
   student_errors=[];teacher_errors=[];filtered_teacher=[];filtered_student=[]
   for s in ep.support:
    pred=model(s.task,W=W);err=torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)*1000;m=s.target_mask&lab.label_valid&legal;f=m&F
    student_errors.append(err[m]);teacher_errors.append(teacher_err[m]);filtered_teacher.append(teacher_err[f]);filtered_student.append(err[f])
   a=teacher_err[S].cpu().numpy();sig=sigma[S].cpu().numpy();proj=res[S].cpu().numpy()
   targets.append({'condition_id':r['job']['id'],'source_group':r['job']['source_group'],'split':r['job']['split'],'sigma_error_correlation':correlation(sig,a),'projection_error_correlation':correlation(proj,a),'unique_S_points':int(S.sum()),'unique_filtered_points':int(F.sum()),'teacher_raw_mm':float(torch.cat(teacher_errors).mean()),'student_raw_mm':float(torch.cat(student_errors).mean()),'teacher_filtered_mm':float(torch.cat(filtered_teacher).mean()) if F.any() else None,'student_filtered_mm':float(torch.cat(filtered_student).mean()) if F.any() else None,'filtered_fraction_above_100mm':float((teacher_err[F]>100).float().mean()) if F.any() else None})
 records=[json.loads((OUT/'cases'/r['job']['id']/'diagnostics.json').read_text()) for r in rows];val=[r for r in records if r['split']=='validation']; contrasts={};mechanism={}
 for steps in (3,10):
  for budget in (.1,1,5):
   reference=f'recovery_2d_{steps}steps_{budget:g}mm'
   for method in ('pseudo_unfiltered','pseudo_filtered','GT_S3D','GT_H3D','visible_weights','visible_state'):
    key=f'{method}_{steps}steps_{budget:g}mm';contrasts[key+'_minus_recovery_gain']=paired_ci([(r['source_group'],r['variants'][reference]['final_metrics']['erased_pve_mm']-r['variants'][key]['final_metrics']['erased_pve_mm']) for r in val])
 for key in val[0]['variants']:
  variants=[r['variants'][key] for r in val];flags=[v['trace'][-1]['self_loss_after']<v['trace'][0]['loss_before'] for v in variants];gains=[r['base_metrics']['erased_pve_mm']-r['variants'][key]['final_metrics']['erased_pve_mm'] for r in val]
  mechanism[key]={'self_loss_decreased':sum(flags),'self_loss_decreased_but_3d_worse':sum(f and g<0 for f,g in zip(flags,gains)),'median_residual_acceleration_mm_s2':float(np.median([v['trace'][-1]['deformation']['mean_residual_acceleration_mm_s2'] for v in variants])) if 'mean_residual_acceleration_mm_s2' in variants[0]['trace'][-1]['deformation'] else None,'deformation_example_keys':list(variants[0]['trace'][-1]['deformation'])}
 result={'diagnostic_only':True,'test_accessed':False,'teacher_quality':targets,'paired_contrasts':contrasts,'mechanism':mechanism,'interpretation_limits':['Fixed old checkpoint probes, not retraining results.','Filtered teacher error and raw teacher error have different point populations; lower selected error is not debiasing.','GT is used for offline quality analysis only.','Support phase was not controlled; GT-S3D transfer failure does not identify phase as sole cause.']};d.write(OUT/'mechanism_analysis.json',result);print('offline quality analysis complete')
if __name__=='__main__':main()
