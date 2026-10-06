"""Paired target-count control: physically hidden evidence remains hidden."""
import json,dataclasses,time
from pathlib import Path
import torch
from .common import *
from .update import baseline
from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry
from motionttt.ttt.sampling import sample_support,decode_fixed_root

def run_worker(rank,workers):
    plan=load_plan();review=json.loads((OUT/'input_visual_audit/review.json').read_text());assert review['approved'] and review['actual_image_inspection']
    for row in plan['development'][rank::workers]:
        if retained(row):continue
        for seed in SUPPORT_SEEDS:
            cells=[]
            for key in plan['cells']:
                ep,cc,r=support_inputs(row,key,seed)
                if ep is None:break
                cells.append((key,ep,cc,r))
            if len(cells)!=8:
                write(OUT/'balanced_eligibility'/row['job']['id']/f'{seed}.json',{'eligible':False,'reason':'not all eight supports available','labels_read':False});continue
            quotas=[min(int(ep.support[i].target_mask.sum()) for _,ep,_,_ in cells) for i in [0,1]]
            for key,ep,cache,receipt in cells:
                config={'stage':'balanced_support','key':key,'support_seed':seed,'kind':'original','basis_seed':20261005,'lr':BASE_LR,'steps':3,'quotas':quotas,'module_sha256':sha256_file(Path(__file__))};name=f'E1_balanced_{key}_s{seed}'
                if completed(row,name,config):continue
                subsets=[]
                for i,s in enumerate(ep.support):
                    indices=s.target_mask.flatten().nonzero().flatten().cpu();generator=torch.Generator().manual_seed(seed+i)
                    # Uniform deterministic targets without exposing any erased inputs.
                    indices=indices[torch.randperm(len(indices),generator=generator)[:quotas[i]]];mask=torch.zeros_like(s.target_mask).flatten();mask[indices.to(mask.device)]=True;subsets.append(mask.reshape_as(s.target_mask))
                a=adapter();base,_=a.generate(cache['final'],a.initial_weight());w=a.initial_weight();trace=[];start=time.perf_counter()
                try:
                    for step in range(3):
                        outputs=sample_support(a,[cache[f'support_{i}'] for i in [0,1]],w);values=[]
                        for i,(s,sample) in enumerate(zip(ep.support,outputs)):
                            pred=decode_fixed_root(a,cache[f'support_{i}'],sample);loss,_=recovery_residual(pred,ep.targets,s.task.context.allowed,subsets[i],'similarity');values.append(loss)
                        loss=torch.stack(values).mean();gradient=torch.autograd.grad(loss,w)[0]
                        if not torch.isfinite(gradient).all():raise InvalidObservationGeometry('Nonfinite balanced gradient')
                        w=(w-BASE_LR*gradient).detach().requires_grad_(True);trace.append({'loss':float(loss.detach()),'gradient_norm':float(gradient.norm())})
                    final,_=a.generate(cache['final'],w);meta={'status':'complete'}
                except InvalidObservationGeometry as exc:final=base;meta={'status':'fallback','reason':str(exc)}
                assert torch.equal(final.root_world,base.root_world);meta.update(configuration=config,seconds=time.perf_counter()-start,trace=trace,supervised_targets=quotas,physical_targets=[int(s.target_mask.sum()) for s in ep.support],all_erased_inputs_remain_hidden=True)
                seal_prediction(row,name,final,ep.targets,meta);a.close()
            print('balanced support',row['job']['id'],seed,flush=True)
