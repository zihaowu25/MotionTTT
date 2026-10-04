"""Function-preserving random feature expansion: diagnostic, not trained large models."""
from pathlib import Path
import argparse,dataclasses,json,sys,time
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
from motionttt.losses.observation_recovery import RecoveryLossConfig,project_world
from motionttt.observations.pixel_occlusion import points_in_rectangles
from motionttt.observations.extraction import FixedImageRectangle
OUT=d.OUT/'capacity'
def worker(rank,workers):
 torch.set_num_threads(2);torch.cuda.set_device(0);config=json.loads(d.CONFIG.read_text());model=model_from_config(config,ProjectPaths.load(),torch.device('cuda'));load_checkpoint(d.CKPT,model);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 plan=json.loads((d.OUT/'plan.json').read_text());seen=set();jobs=[]
 for j in plan['jobs']:
  if j['split']=='validation' and j['clip_id'] not in seen:jobs.append(j);seen.add(j['clip_id'])
 for job in jobs[rank::workers]:
  file=OUT/(job['task_id']+'.json')
  if file.exists():continue
  torch.manual_seed(20261004);ep,_=load_episode_bank(job['path'],'cuda',job['metadata']);obs=load_observation_bundle(job['row']['observations']);lab=load_motion_labels(job['row']['labels'],obs.frame_ids).to('cuda');gt=lab.mesh_world-lab.root_world[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets);rects=[FixedImageRectangle(**r) for r in job['metadata']['pixel_plan']['deployment_rectangles']];region=points_in_rectangles(uv,ep.targets.image_size,rects)&legal&lab.label_valid;Wbase=model.initial_fast_weights(detach=True);rec=dataclasses.replace(RecoveryLossConfig(**config['recovery_loss']),trust_weight=0)
  with torch.no_grad():base=model(ep.final_task,W=Wbase).detached()
  if not ep.support or not bool(region.any()):d.write(file,{'task_id':job['task_id'],'status':'unavailable'});continue
  W=clone_fast_weights(Wbase,detach=True,requires_grad=True);loss,_=d.bundle(model,ep,W,Wbase,rec);budget=float(d.norm(d.grads(loss,W)))
  record={'task_id':job['task_id'],'clip_id':job['clip_id'],'source_group':job['source_group'],'status':'complete','diagnostic_only':True,'expansion_not_meta_trained':True,'initial_output_preserved':True,'constant_update_norm_per_step':budget,'trust_weight_all_controls':0,'base_erased_pve_mm':float(d.oracle_loss(base,gt,region)*1000),'variants':{}}
  for hidden in [128,512,1024]:
   extra=hidden-128;init={k:v.clone() for k,v in Wbase.items()}
   if extra:
    init['gate']=torch.cat([init['gate'],torch.randn(128,extra,device='cuda')*.1],1);init['value']=torch.cat([init['value'],torch.randn(128,extra,device='cuda')*.1],1);init['out']=torch.cat([init['out'],torch.zeros(extra,128,device='cuda')],0)
   with torch.no_grad():diff=float((model(ep.final_task,W=init).centered_mesh-base.centered_mesh).abs().max())
   if diff>1e-6:raise ValueError('Expansion changed static output')
   for oracle in [False,True]:
    for lr in [1.,10.]:
     W=clone_fast_weights(init,detach=True,requires_grad=True);trace=[];initialcos=None
     for step in range(1,4):
      ssl,_=d.bundle(model,ep,W,init,rec);gs=d.grads(ssl,W);gh=d.grads(d.oracle_loss(model(ep.final_task,W=W),gt,region),W)
      if step==1:initialcos=d.cosine(gs,gh)
      g=gh if oracle else gs;scale=budget/d.norm(g).clamp_min(1e-20);W={k:(W[k]-lr*scale*g[k]).detach().requires_grad_(True) for k in d.KEYS}
      with torch.no_grad():pred=model(ep.final_task,W=W);pve=float(d.oracle_loss(pred,gt,region)*1000);change=float(torch.linalg.vector_norm(pred.centered_mesh-base.centered_mesh,dim=-1)[region].mean()*1000)
      trace.append({'step':step,'erased_pve_mm':pve,'gain_mm':record['base_erased_pve_mm']-pve,'change_mm':change})
     name=f'width{hidden}_'+('oracle' if oracle else 'self')+f'_lr{lr:g}';record['variants'][name]={'parameters':sum(v.numel() for v in init.values()),'initial_output_max_diff_m':diff,'initial_cosine_self_erased':initialcos,'trace':trace}
  task=ep.final_task;p=task.proposal.centered_mesh.detach().clone().requires_grad_(True);probe=dataclasses.replace(task,proposal=dataclasses.replace(task.proposal,centered_mesh=p));rr=rects[0];t=(rr.first_frame+rr.stop_frame)//2;candidates=torch.nonzero(region[t]).flatten();vertex=int(candidates[0]) if len(candidates) else 0;prediction=model(probe,W=Wbase);delta=prediction.centered_mesh[t,vertex]-p[t,vertex];gradient=torch.autograd.grad(delta.sum(),p)[0];time_norm=torch.linalg.vector_norm(gradient.flatten(1),dim=1);record['direct_temporal_sensitivity']={'probe_frame':t,'vertex':vertex,'gradient_norm_by_frame':time_norm.cpu().tolist(),'nonzero_frame_indices':torch.nonzero(time_norm>1e-12).flatten().cpu().tolist(),'scope':'Adapter residual only, fixed fast state. Frozen DuoMo proposal itself uses whole-video context.'};d.write(file,record);print(json.dumps({'task':job['task_id'],'capacity_controls':len(record['variants'])}),flush=True)
 d.write(OUT/f'worker_{rank}_status.json',{'completed':True})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();worker(a.rank,a.workers)
