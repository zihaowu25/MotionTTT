"""Exact two-GPU support partitioning versus the single-GPU reference."""
import os,time
import json
from datetime import timedelta
import torch
import torch.distributed as dist
from .runtime import OUT,config,precision,rows,load_episode,write,sha,source_binding
from .offline import Geometry,Labels
from .training import recomputed_meta_gradient
from motionttt.backbones.gem.adapter import GEMAdapter


def run():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    precision();a=GEMAdapter(config())
    chosen=json.loads((OUT/'protocol/training_precision.json').read_text())['chosen']
    path=OUT/'debug'/('meta_reference.pt' if chosen=='fp32' else f'meta_reference_{chosen}.pt')
    reference=torch.load(path,map_location='cpu',weights_only=True)
    a.basis=torch.nn.Parameter(reference['basis'].cuda())
    from .training_precision import install,read_labels_fp32
    restore=install(a,chosen)
    row=next(r for r in rows('train') if r['job']['id']==reference['id'])
    episode,_=load_episode(row);geometry=Geometry();label=read_labels_fp32(Labels(geometry).load,row,episode,training=True)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    loss,trace,gradient=recomputed_meta_gradient(a,episode,reference['cfg'],label,geometry)
    expected=reference['gradient_three_step'].cuda();error=float((gradient-expected).norm()/expected.norm().clamp_min(1e-12))
    maximum=float((gradient-expected).abs().max())
    if error>.003 or not torch.allclose(gradient,expected,atol=2e-7,rtol=3e-3):
        raise AssertionError(f'Support partition changed the exact meta gradient: {error}, {maximum}')
    report=dict(passed=True,world_size=dist.get_world_size(),supports=2,inner_steps=3,sampling_steps=50,
        gradient_relative_l2=error,gradient_max_abs=maximum,outer_loss=float(loss),
        reference_outer_loss=float(reference['outer_loss']),seconds=time.monotonic()-start,
        peak_gib=torch.cuda.max_memory_allocated()/1024**3,source_files=source_binding(),
        reference_sha256=sha(path),offline_precision=chosen,
        gradient_aggregation='mean of same-video support gradients and Hessian-vector products, no cross-video state')
    if dist.get_rank()==0:write(OUT/'debug/distributed_meta_acceptance.json',report);print(report,flush=True)
    restore();a.close();dist.barrier();dist.destroy_process_group()
