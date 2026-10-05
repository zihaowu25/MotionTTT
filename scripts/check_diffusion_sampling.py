"""Check graph-preserving full 50-step sampling; labels are not loaded."""
from pathlib import Path
import sys,json,time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
from train_diffusion_pilot import chunk_recovery
p=d.binding();prov=d.provider();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;r=p['rows'][0];ep=d.load(r);c=d.cache_load(r);pseudo=d.teacher(r);a=DiffusionAdapter(prov,96,'denoiser');W=a.initial_weight();start=time.time()
reference=a.sample(c['final']['batch'],W).detach();sample=differentiable_sample(a,c['final'],W);error=float((reference-sample).abs().max());print({'sampler_max_abs':error},flush=True);assert error<1e-5
pred=a.decode(sample,c['final']['batch'],c['final']['root_weights'],True);loss=(torch.sqrt((pred.centered_mesh-pseudo).square().sum(-1)+1e-6)-.001)[ep.O].mean();g=torch.autograd.grad(loss,W)[0];assert bool(torch.isfinite(g).all()) and float(g.norm())>0
inner=chunk_recovery(a,c,ep,W,'2d',None);inner_grad=torch.autograd.grad(inner,W,create_graph=True)[0];fast=W-.02*inner_grad;sample=differentiable_sample(a,c['final'],fast);pred=a.decode(sample,c['final']['batch'],c['final']['root_weights'],True);loss=(torch.sqrt((pred.centered_mesh-pseudo).square().sum(-1)+1e-6)-.001)[ep.O].mean();meta=torch.autograd.grad(loss,W)[0];assert bool(torch.isfinite(meta).all()) and float(meta.norm())>0
result={'complete':True,'contains_labels':False,'steps':50,'sampler_max_abs_error':error,'full_sampler_gradient_norm':float(g.norm()),'one_update_full_sampler_meta_gradient_norm':float(meta.norm()),'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-start,'guidance_semantics':'Hessian tracked, with upstream guidance-internal explicit detaches retained','source_sha256':d.sha256_file(ROOT/'motionttt/backbones/differentiable_ddim.py')};d.write(d.OUT/'sampling_checks.json',result);print(json.dumps(result),flush=True)
