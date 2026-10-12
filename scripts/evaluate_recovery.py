"""Paired formal research-split audit with labels opened after prediction export."""
from pathlib import Path
import argparse,sys,json,dataclasses,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.paths import ProjectPaths
from motionttt.contracts import MotionPrediction
from motionttt.workflow import model_from_config
from motionttt.training.checkpoint import load_checkpoint
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.runtime import sha256_file
from motionttt.inference.adaptation import static_prediction,adapt_episode,AdaptationConfig
from motionttt.inference.output import save_prediction
from motionttt.losses.observation_recovery import RecoveryLossConfig,project_world
from motionttt.evaluation.metrics import evaluate_prediction
from motionttt.observations.pixel_occlusion import points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1')
OUT=ROOT/'assets/runs/formal_recovery_v1/acceptance'
CONTROLS=[('frozen','frozen',None,0),('warmup_static','frozen',None,0),('warmup_ttt','frozen','relative',1.),('meta_static','frozen',None,0),('meta_ttt','frozen','relative',1.)]
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',default=str(DATA/'manifests/clips.jsonl'));p.add_argument('--bank-index',default=str(ROOT/'assets/preparation/formal_recovery_v1/episode_bank.json'));p.add_argument('--output-dir',default=str(OUT));p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--warmup',required=True);p.add_argument('--split',choices=['validation','test'],required=True);a=p.parse_args();torch.set_num_threads(2)
 if torch.cuda.device_count()!=1:raise ValueError('Expose one GPU per evaluator')
 torch.cuda.set_device(0);device=torch.device('cuda:0')
 config=json.loads(Path(a.config).read_text());rows={x['clip_id']:x for x in [json.loads(y) for y in Path(a.manifest).read_text().splitlines()]}
 banks=json.loads(Path(a.bank_index).read_text());banks=[b for b in banks if b['split']==a.split]
 out=Path(a.output_dir)/a.split;out.mkdir(parents=True,exist_ok=True);results=[];checkpoints={'warmup':Path(a.warmup),'meta':Path(a.checkpoint)}
 models={};checkpoint_hashes={};initialization={}
 for kind,checkpoint in checkpoints.items():
  tick=time.perf_counter();model=model_from_config(config,ProjectPaths.load(),device);load_checkpoint(checkpoint,model);model.eval();torch.cuda.synchronize()
  models[kind]=model;checkpoint_hashes[kind]=sha256_file(checkpoint);initialization[kind]=time.perf_counter()-tick
 for bank in banks[a.rank::a.workers]:
  assert sha256_file(bank['path'])==bank['sha256'];ep,metadata=load_episode_bank(bank['path'],device,bank['metadata']);assert ep.labels is None
  row=rows[bank['clip_id']]
  if sha256_file(row['observations'])!=row['observations_sha256']:raise ValueError('Observation source changed')
  obs=load_observation_bundle(row['observations']).to(device)
  if obs.clip_id!=row['clip_id'] or metadata['observations_sha256']!=row['observations_sha256']:raise ValueError('Observation bank identity changed')
  for control,policy,mode,lr in CONTROLS:
   start=time.time();adapted=None
   if control=='frozen':
    q=ep.final_task.proposal;pred=MotionPrediction(q.centered_mesh,q.root_step,q.root_world(),q.mesh_world())
   else:
    kind='warmup' if control.startswith('warmup') else 'meta';model=models[kind];checkpoint=checkpoints[kind]
    if model.config.root_policy!=policy:raise ValueError('Primary control requires identical frozen root policy')
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    if mode:
     # Legacy ablation keeps old selection; guarded variants require restored-O check.
     guard=policy!='legacy'
     ac=AdaptationConfig(test_steps=3,test_lr=lr,task_batch_size=4,check_steps=(1,3),improvement_threshold=1e-6,
        max_visible_score_increase=0. if guard else None,max_root_change_m=(0. if policy=='frozen' else .002) if guard else None)
     recovery=RecoveryLossConfig(**{**config['recovery_loss'],'projection_mode':mode})
     adapted=adapt_episode(ep,model,ac,recovery);pred=adapted.prediction
     if len(adapted.trace)!=3 and adapted.reason not in ('insufficient_independent_observations','invalid_initial_check','FloatingPointError','InvalidRecoveryTask'):raise RuntimeError('Incomplete recovery updates')
    else:pred=static_prediction(model,ep.final_task)
    if any(not torch.equal(p,before[n]) for n,p in model.named_parameters()):raise ValueError('Slow weights changed at inference')
   torch.cuda.synchronize();elapsed=time.time()-start
   folder=out/control/bank['task_id'];save_prediction(folder,pred,obs,
      {'labels_loaded_during_inference':False,'bank_sha256':bank['sha256'],'root_policy':policy,'projection_mode':mode,
       'test_lr':lr,'research_split':a.split,'formal_benchmark':False,'same_condition_proposal_key':ep.final_task.cache_key,'checkpoint_sha256':None if control=='frozen' else checkpoint_hashes[kind],'pixel_plan':metadata['pixel_plan'],'slow_weights_unchanged':True},adapted,ep.O,ep.H,ep.V)
   # Offline labels are used only for evaluating already exported predictions.
   if sha256_file(row['labels'])!=row['labels_sha256']:raise ValueError('Labels changed')
   labels=load_motion_labels(row['labels'],obs.frame_ids).to(device)
   metrics=evaluate_prediction(pred,labels,obs,ep.H,ep.O)
   uv,_,legal=project_world(labels.mesh_world,ep.targets)
   rectangles=[FixedImageRectangle(**r) for r in metadata['pixel_plan']['deployment_rectangles']]
   region=points_in_rectangles(uv,obs.image_size,rectangles)&legal&labels.label_valid
   gtcenter=labels.mesh_world-labels.root_world[:,None]
   errors=torch.linalg.vector_norm(pred.centered_mesh-gtcenter,dim=-1)*1000
   metrics['erased_region_centered_pve_mm']=float(errors[region].mean()) if bool(region.any()) else None
   metrics['erased_region_points']=int(region.sum())
   outside=labels.label_valid&~region&legal
   metrics['outside_erased_region_centered_pve_mm']=float(errors[outside].mean())
   rv=labels.root_valid&obs.frame_valid;first=int(torch.nonzero(rv)[0]);relpred=pred.root_world-pred.root_world[first];relgt=labels.root_world-labels.root_world[first]
   metrics['relative_root_error_mm']=float(torch.linalg.vector_norm(relpred[rv]-relgt[rv],dim=-1).mean()*1000)
   staticroot=ep.final_task.proposal.root_world()
   metrics['maximum_root_deviation_from_proposal_mm']=float(torch.linalg.vector_norm(pred.root_world-staticroot,dim=-1).max()*1000)
   if policy=='frozen' and not torch.equal(pred.root_world,staticroot):raise ValueError('Fixed root deviated')
   result={'task_id':bank['task_id'],'clip_id':bank['clip_id'],'band':bank['band'],'control':control,'seconds':elapsed,'timing_scope':'cached proposal inference, model initialization amortized',
       'metrics':metrics,'adaptation':None if adapted is None else {f.name:getattr(adapted,f.name) for f in dataclasses.fields(adapted) if f.name!='prediction'}}
   (folder/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');results.append(result)
   (out/f'worker_{a.rank}.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
   print(json.dumps({'task':bank['task_id'],'control':control,'erased_pve':metrics['erased_region_centered_pve_mm'],'selected_step':None if adapted is None else adapted.selected_step}),flush=True)
   del labels
 (out/f'status_{a.rank}.json').write_text(json.dumps({'completed':True,'outputs':len(results),'model_initialization_seconds':initialization}))
if __name__=='__main__':main()
