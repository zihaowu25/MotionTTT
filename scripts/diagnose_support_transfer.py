"""Paired support controls with identical per-step fast-update norm, no labels in updates."""
from pathlib import Path
import argparse,json,sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from motionttt.workflow import model_from_config
from motionttt.paths import ProjectPaths
from motionttt.training.checkpoint import load_checkpoint
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.models.fast_weights import clone_fast_weights
from motionttt.losses.observation_recovery import RecoveryLossConfig,project_world
from motionttt.observations.pixel_occlusion import points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
OUT=d.OUT/'controlled';DEST=OUT/'normmatched'
def worker(rank,workers):
 torch.set_num_threads(2);torch.cuda.set_device(0);cfg=json.loads(d.CONFIG.read_text());model=model_from_config(cfg,ProjectPaths.load(),torch.device('cuda'));load_checkpoint(d.CKPT,model);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 plan=json.loads((OUT/'plan.json').read_text());groups={}
 for j in plan['jobs']:groups.setdefault(j['condition_id'],[]).append(j)
 rec=RecoveryLossConfig(**cfg['recovery_loss']);W0=model.initial_fast_weights(detach=True)
 for ident,jobs in list(groups.items())[rank::workers]:
  file=DEST/(ident+'.json')
  if file.exists():continue
  episodes={};gn=[]
  for j in jobs:
   ep,_=load_episode_bank(j['path'],'cuda',j['metadata']);episodes[j['support_mode']]=ep;W=clone_fast_weights(W0,detach=True,requires_grad=True);loss,_=d.bundle(model,ep,W,W0,rec);gn.append(float(d.norm(d.grads(loss,W))))
  budget=sum(gn)/len(gn);ep=next(iter(episodes.values()));obs=load_observation_bundle(jobs[0]['row']['observations']);lab=load_motion_labels(jobs[0]['row']['labels'],obs.frame_ids).to('cuda');gt=lab.mesh_world-lab.root_world[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets);rects=[FixedImageRectangle(**r) for r in jobs[0]['metadata']['pixel_plan']['deployment_rectangles']];region=points_in_rectangles(uv,ep.targets.image_size,rects)&legal&lab.label_valid
  with torch.no_grad():base=model(ep.final_task,W=W0);basepve=float(d.oracle_loss(base,gt,region)*1000)
  result={'condition_id':ident,'clip_id':jobs[0]['clip_id'],'source_group':jobs[0]['source_group'],'diagnostic_only':True,'budget_computed_without_labels':True,'per_step_update_norm_before_lr':budget,'base_pve_mm':basepve,'modes':{}}
  for mode,ep in episodes.items():
   result['modes'][mode]={}
   for lr in [1.,10.]:
    W=clone_fast_weights(W0,detach=True,requires_grad=True);trace=[]
    for step in range(1,4):
     loss,_=d.bundle(model,ep,W,W0,rec);g=d.grads(loss,W);scale=budget/d.norm(g).clamp_min(1e-20);W={k:(W[k]-lr*scale*g[k]).detach().requires_grad_(True) for k in d.KEYS}
     with torch.no_grad():pred=model(ep.final_task,W=W);pve=float(d.oracle_loss(pred,gt,region)*1000)
     trace.append({'step':step,'pve_mm':pve,'gain_mm':basepve-pve})
    result['modes'][mode][f'lr{lr:g}']=trace
  d.write(file,result);print(json.dumps({'condition':ident}),flush=True)
 d.write(DEST/f'worker_{rank}_status.json',{'completed':True})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();worker(a.rank,a.workers)
