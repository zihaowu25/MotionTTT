"""Paired frozen/static/TTT inference; read body labels only after motion export."""
import argparse, dataclasses, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.paths import ProjectPaths
from motionttt.contracts import MotionPrediction
from motionttt.workflow import read_experiment,model_from_config,loss_configs,configs_for_episode
from motionttt.runtime import sha256_file
from motionttt.data.resident_pilot import resident_bank
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.training.checkpoint import load_checkpoint
from motionttt.data.episodes import _sample
from motionttt.observations.reliability import ReliabilityConfig,reliable_mask
from motionttt.inference.adaptation import static_prediction,adapt_episode,AdaptationConfig
from motionttt.inference.output import save_prediction
from motionttt.evaluation.metrics import evaluate_prediction

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['config','manifest','bank-index','output-dir','warmup','meta']:p.add_argument('--'+name,required=True)
 p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(2);device=torch.device('cuda:0')
 config=read_experiment(a.config,ProjectPaths.load());recovery,_=loss_configs(config);model=model_from_config(config,ProjectPaths.load(),device)
 # This loader cannot open label files; it verifies only observation/bank checksums.
 episodes=resident_bank(a.manifest,a.bank_index,'validation',device,False)
 checkpoints={'warmup':a.warmup,'meta':a.meta};results=[];out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 for ep,obs,row,bank in episodes[a.rank::a.workers]:
  assert ep.labels is None
  episode_config=configs_for_episode(config,ProjectPaths.load(),obs)
  initial=reliable_mask(obs,ReliabilityConfig(episode_config.min_confidence,episode_config.max_speed_pixels_per_second,episode_config.allow_diagnostic_visibility))
  explicit=torch.zeros_like(initial) if bank["deployment_seconds"]==0 else _sample(initial,obs,episode_config,bank["deployment_seconds"],bank["seed"]+1,"temporal")
  gap=explicit.any(-1);assert not bool((explicit & ~ep.H).any())
  if bool(gap.any()):assert not bool(ep.final_task.context.feature_allowed[gap].any())
  for control in ['frozen','warmup_static','warmup_ttt','meta_static','meta_ttt']:
   adapted=None;torch.cuda.synchronize();start=time.perf_counter()
   if control=='frozen':
    proposal=ep.final_task.proposal;prediction=MotionPrediction(proposal.centered_mesh,proposal.root_step,proposal.root_world(),proposal.mesh_world())
   else:
    stage=control.split('_')[0];load_checkpoint(checkpoints[stage],model);model.eval()
    before={name:p.detach().clone() for name,p in model.named_parameters()}
    if control.endswith('ttt'):
     adapted=adapt_episode(ep,model,AdaptationConfig(**config['adaptation']),recovery);prediction=adapted.prediction
     if len(adapted.trace)!=config['adaptation']['test_steps'] or any('failure' in r for r in adapted.trace):raise RuntimeError('Incomplete adaptation updates')
     if not all(r['gradient_norm']>0 for r in adapted.trace):raise ValueError('No test adaptation gradient')
    else:prediction=static_prediction(model,ep.final_task)
    if any(not torch.equal(p,before[name]) for name,p in model.named_parameters()):raise ValueError('Inference altered trained parameters')
   torch.cuda.synchronize();seconds=time.perf_counter()-start
   case=f"{bank['metadata']['candidate_id']}_H{bank['deployment_seconds']:g}";folder=out/control/case
   metadata={'control':control,'scope':'independent_source_internal_real_rgb_pilot','labels_loaded_during_inference':False,'bank_sha256':bank['sha256'],'same_condition_proposal_key':ep.final_task.cache_key,'checkpoint_sha256':None if control=='frozen' else sha256_file(checkpoints[control.split('_')[0]]),'inference_seconds_excluding_offline_task_preparation':seconds,'forced_gap_seconds':bank['deployment_seconds'],'slow_parameters_unchanged':True}
   save_prediction(folder,prediction,obs,metadata,adapted,ep.O,ep.H,ep.V)
   # Open separate 3D labels only after the complete label-free prediction exists.
   if sha256_file(row['labels'])!=row['labels_sha256']:raise ValueError('Label checksum mismatch')
   labels=load_motion_labels(row['labels'],obs.frame_ids).to(device)
   metrics=evaluate_prediction(prediction,labels,obs,ep.H,ep.O)
   rv=labels.root_valid & obs.frame_valid;first=int(torch.nonzero(rv)[0]);predrel=prediction.root_world-prediction.root_world[first];gtrel=labels.root_world-labels.root_world[first]
   metrics['relative_root_error_mm']=float(torch.linalg.vector_norm(predrel[rv]-gtrel[rv],dim=-1).mean()*1000)
   centered_gt=labels.mesh_world-labels.root_world[:,None]
   gap_points=labels.label_valid & gap[:,None] & rv[:,None]
   metrics['forced_gap_centered_pve_mm']=float(torch.linalg.vector_norm(prediction.centered_mesh[gap_points]-centered_gt[gap_points],dim=-1).mean()*1000) if bool(gap_points.any()) else None
   joints=prediction.joints_world if prediction.joints_world is not None else torch.einsum('jn,tnc->tjc',obs.joint_regressor,prediction.mesh_world)
   gap_joints=labels.joint_valid & gap[:,None] & rv[:,None]
   diff=(joints-prediction.root_world[:,None])-(labels.joints_world-labels.root_world[:,None])
   metrics['forced_gap_centered_mpjpe_mm']=float(torch.linalg.vector_norm(diff[gap_joints],dim=-1).mean()*1000) if bool(gap_joints.any()) else None
   metrics['forced_gap_frames']=int(gap.sum())
   metrics['forced_gap_frame_ids']=obs.frame_ids[gap].cpu().tolist()
   result={'clip_id':row['clip_id'],'case':case,'control':control,'gap_seconds':bank['deployment_seconds'],'inference_seconds':seconds,'metrics':metrics,'adaptation':None if adapted is None else {f.name:getattr(adapted,f.name) for f in dataclasses.fields(adapted) if f.name!='prediction'}}
   (folder/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');results.append(result)
   (out/f'worker_{a.rank}.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n');print(json.dumps({'case':case,'control':control,'centered_mpjpe_mm':metrics['centered_mpjpe_mm'],'selected_step':None if adapted is None else adapted.selected_step}),flush=True)
   del labels
 (out/f'worker_{a.rank}_status.json').write_text(json.dumps({'completed':True,'outputs':len(results),'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3},indent=2)+'\n')
if __name__=='__main__':main()
