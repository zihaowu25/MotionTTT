"""GPU mechanism checks for replay gradients, batching, resets and label isolation."""
from pathlib import Path
import sys,json,dataclasses,time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.diffusion_chunks import replay_chunk
from train_diffusion_pilot import chunk_recovery
p=d.binding();prov=d.provider();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;r=p['rows'][0];ep=d.load(r);c=d.cache_load(r);pseudo=d.teacher(r);before={k:v.detach().clone() for k,v in prov.model.ws_model.named_parameters()};result={'source_files':p['source_files'],'contains_3d_labels':False,'cases':{}}
for loc in ['denoiser','condition']:
 a=DiffusionAdapter(prov,96,loc);W=a.initial_weight();base,_=a.generate(c['final'],None);zero,_=a.generate(c['final'],W);assert torch.equal(base.mesh_world,zero.mesh_world)
 seq=d.recovery(a,c,ep,W,'teacher3d',pseudo);gseq=torch.autograd.grad(seq,W)[0];bat=chunk_recovery(a,c,ep,W,'teacher3d',pseudo);gbat=torch.autograd.grad(bat,W,create_graph=True)[0]
 relative=float((gseq-gbat).norm()/gseq.norm());print({'location':loc,'batch_relative_gradient_error':relative,'sequential_loss':float(seq),'batched_loss':float(bat)},flush=True);assert relative<1e-4
 # Artificial targets at truly missing H do not affect a support-only gradient.
 fake=pseudo+ep.H[...,None]*100;bad=chunk_recovery(a,c,ep,W,'teacher3d',fake);gbad=torch.autograd.grad(bad,W)[0];assert torch.equal(gbad,gbat)
 modified=dataclasses.replace(ep,targets=dataclasses.replace(ep.targets,uv=ep.targets.uv+ep.H[...,None]*10000))
 l2=chunk_recovery(a,c,ep,W,'2d',None);g2=torch.autograd.grad(l2,W)[0];lbad=chunk_recovery(a,c,modified,W,'2d',None);g2bad=torch.autograd.grad(lbad,W)[0];assert torch.equal(g2,g2bad)
 direction=gbat.detach()/gbat.detach().norm();eps=.001
 plus=chunk_recovery(a,c,ep,(W+eps*direction).detach().requires_grad_(True),'teacher3d',pseudo);minus=chunk_recovery(a,c,ep,(W-eps*direction).detach().requires_grad_(True),'teacher3d',pseudo);fd=float((plus-minus)/(2*eps));analytic=float(gbat.norm());fd_error=abs(fd-analytic)/analytic;assert fd_error<.05
 fast=W-.1*gbat;outer=torch.stack([(torch.sqrt((pred.centered_mesh-pseudo).square().sum(-1)+1e-6)-.001)[ep.O].mean() for pred in replay_chunk(a,[c['final']],fast)]).mean();meta=torch.autograd.grad(outer,W)[0];assert bool(torch.isfinite(meta).all()) and float(meta.norm())>0
 changed,_=a.generate(c['final'],(W+.01*direction).detach());rms=float((changed.centered_mesh-zero.centered_mesh).square().sum(-1).mean().sqrt()*1000);assert rms>0
 reset,_=a.generate(c['final'],a.initial_weight());assert torch.equal(reset.mesh_world,zero.mesh_world)
 result['cases'][loc]={'zero_sampler_max_abs_m':0.,'batched_gradient_relative_error':relative,'finite_difference_relative_error':fd_error,'first_gradient_norm':analytic,'meta_gradient_norm':float(meta.norm()),'output_rms_response_mm':rms,'hidden_target_gradient_invariance':True,'video_reset_exact':True};a.close()
assert all(torch.equal(v,before[k]) for k,v in prov.model.ws_model.named_parameters());result['frozen_backbone_unchanged']=True;result['complete']=True;result['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/2**30;d.write(d.OUT/'mechanism_checks.json',result);print(json.dumps(result,indent=2),flush=True)
