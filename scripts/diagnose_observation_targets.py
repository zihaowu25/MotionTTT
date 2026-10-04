"""Offline intervention: observed 2D labels versus projected true 2D; not inference."""
from pathlib import Path
import argparse,dataclasses,json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from motionttt.workflow import model_from_config
from motionttt.paths import ProjectPaths
from motionttt.training.checkpoint import load_checkpoint
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.models.fast_weights import clone_fast_weights
from motionttt.losses.observation_recovery import RecoveryLossConfig,project_world,self_supervised_loss
from motionttt.observations.pixel_occlusion import points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
OUT=d.OUT/'observation_targets'
def worker(rank,workers):
 torch.set_num_threads(2);torch.cuda.set_device(0);cfg=json.loads(d.CONFIG.read_text());model=model_from_config(cfg,ProjectPaths.load(),torch.device('cuda'));load_checkpoint(d.CKPT,model);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 plan=json.loads((d.OUT/'plan.json').read_text());jobs=[j for j in plan['jobs'] if j['split']=='validation'];rec=RecoveryLossConfig(**cfg['recovery_loss'])
 for job in jobs[rank::workers]:
  file=OUT/(job['task_id']+'.json')
  if file.exists():continue
  ep,_=load_episode_bank(job['path'],'cuda',job['metadata']);obs=load_observation_bundle(job['row']['observations']);lab=load_motion_labels(job['row']['labels'],obs.frame_ids).to('cuda');gt=lab.mesh_world-lab.root_world[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets);rects=[FixedImageRectangle(**r) for r in job['metadata']['pixel_plan']['deployment_rectangles']];region=points_in_rectangles(uv,ep.targets.image_size,rects)&legal&lab.label_valid;record={'task_id':job['task_id'],'clip_id':job['clip_id'],'source_group':job['source_group'],'diagnostic_only':True,'uses_3d_labels_to_project_gt2d':True,'variants':{}}
  if not ep.support or not bool(region.any()) or bool((ep.A&~(legal&lab.label_valid)).any()):record['status']='unavailable';d.write(file,record);continue
  epgt=dataclasses.replace(ep,targets=dataclasses.replace(ep.targets,uv=uv.detach()));W0=model.initial_fast_weights(detach=True)
  with torch.no_grad():base=model(ep.final_task,W=W0).detached();basepve=float(d.oracle_loss(base,gt,region)*1000)
  record['base_pve_mm']=basepve;record['status']='complete';record['observed_2d_epe_pixels']=float(torch.linalg.vector_norm(uv-ep.targets.uv,dim=-1)[ep.A].mean())
  for lr in [1.,10.]:
   W=clone_fast_weights(W0,detach=True,requires_grad=True);trace=[];initialcos=None
   for step in range(1,4):
    loss,_=d.bundle(model,ep,W,W0,rec);gs=d.grads(loss,W);true_loss,_=d.bundle(model,epgt,W,W0,rec);g=d.grads(true_loss,W);gh=d.grads(d.oracle_loss(model(ep.final_task,W=W),gt,region),W)
    if step==1:initialcos=d.cosine(g,gh)
    scale=d.norm(gs)/d.norm(g).clamp_min(1e-20);g={k:g[k]*scale for k in d.KEYS};gn=d.norm(g);scale2=(1/gn.clamp_min(1e-12)).clamp(max=1);W={k:(W[k]-lr*scale2*g[k]).detach().requires_grad_(True) for k in d.KEYS}
    with torch.no_grad():pred=model(ep.final_task,W=W);pve=float(d.oracle_loss(pred,gt,region)*1000)
    trace.append({'step':step,'pve_mm':pve,'gain_mm':basepve-pve})
   record['variants'][f'gt2d_lr{lr:g}']={'cosine_gt2d_erased3d':initialcos,'trace':trace}
  d.write(file,record);print(json.dumps({'task':job['task_id'],'gt2d_gain':record['variants']['gt2d_lr1']['trace'][-1]['gain_mm']}),flush=True)
 d.write(OUT/f'worker_{rank}_status.json',{'completed':True})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();worker(a.rank,a.workers)
