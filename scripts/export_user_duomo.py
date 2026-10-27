"""Export frozen and formal Meta-DuoMo TTT user-video meshes without labels."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from export_demo_duomo import sha,read,write,no_labels,demo_gate,make_adapter,generate_mesh,STEPS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
    torch.cuda.set_device(torch.device(args.device));torch.set_num_threads(2)
    os.environ['MOTIONTTT_POSE_RUN']='formal_paper_20261009_v2'
    from motionttt.pose_recovery import runtime as rt
    from motionttt.ttt.inputs import load_inputs
    from motionttt.ttt.geometry import recovery_loss,InvalidObservationGeometry
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.backbones.body_export import BodyExporter
    plan,migration=demo_gate(rt); row=read(args.input_receipt)
    if row['labels_read'] is not False:raise ValueError('User input is not label-free')
    observations=load_observation_bundle(row['observations'])
    if sha(row['observations'])!=row['observations_sha256']:raise ValueError('Observations changed')
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    checkpoint=rt.OUT/'training/similarity_historical_seed11_n1024/final.pt'
    cp=read(checkpoint.with_name('receipt.json'))
    if not cp['complete'] or cp['optimizer_updates']!=1024 or sha(checkpoint)!=cp['checkpoint_sha256']:
        raise ValueError('Formal DuoMo weight not complete')
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    state=torch.load(checkpoint,map_location=args.device,weights_only=True);cfg=copy.deepcopy(state['config'])
    if cfg['loss_mode']!='similarity' or cfg['inner_steps']!=3 or cfg['training_mode']!='meta':
        raise ValueError('Unexpected formal training config')
    binding=dict(input_receipt_sha256=sha(args.input_receipt),checkpoint_sha256=sha(checkpoint),script_sha256=sha(__file__),
                 source_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                 source_files=rt.source_files(),source_compatibility=migration,config=cfg,requested_steps=list(STEPS),
                 source_video='user-provided test.mp4',camera_source=observations.metadata['camera_source'],
                 no_3d_labels_available=True,chunk_policy='W0 reset per nonoverlapping120-frame chunk')
    receipt=output/'receipt.json'
    if receipt.exists():
        previous=read(receipt)
        if previous['binding']!=binding:raise ValueError('Existing user export binding mismatch')
        if previous.get('complete'):
            for item in previous['variants'].values():
                if sha(output/item['path'])!=item['sha256']:raise ValueError('Export changed')
            print('Verified complete user DuoMo export',output,flush=True);return
    start=time.monotonic()
    with no_labels():
        ep,cache=load_inputs(row,args.device)
        if ep.labels is not None or not torch.equal(ep.targets.frame_ids.cpu(),observations.frame_ids):
            raise ValueError('Label/frame boundary violated')
        a=make_adapter(rt,plan);a.basis=state['basis'].detach().to(args.device)
        original_model=a.provider.upstream_root/'data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz'
        historical_alias=ROOT/'assets/body_models/converter_neutral/SMPLX_NEUTRAL.npz'
        if sha(original_model)!=sha(historical_alias):raise ValueError('Body converter model bytes changed')
        exporter=BodyExporter(a.provider.upstream_root,output/'conversion_runtime',args.device)
        exporter.provenance['run_local_alias_reason']='Preserve identical historical shared asset; isolated run-local alias'
        exporter.provenance['historical_alias_sha256']=sha(historical_alias)
        rt.strict_precision();frozen=[(p,p._version) for n in (a.provider.model.cs_model,a.provider.model.ws_model) for p in n.parameters()]
        if any(p.requires_grad for p,_ in frozen):raise ValueError('Backbone not frozen')
        weight=a.initial_weight()
        with torch.no_grad():base,_=a.generate(cache['final'],weight)
        variants={'00':dict(generate_mesh(exporter,base,ep.targets,output,0),status='complete')}
        write(output/'k00.json',variants['00'])
        mask=Path(row['bank']).parent/'deployment.npz'
        write(output/'input.json',dict(rgb_paths=list(observations.rgb_paths),deployment_mask_path=str(mask),
                                     camera_source=observations.metadata['camera_source']))
        trace=[];reason=row['metadata'].get('fallback_reason')
        for step in range(1,21):
            if reason is None:
                try:
                    loss,details=recovery_loss(a,cache,ep,weight,cfg['loss_mode'],cfg['chunk_size'])
                    gradient=torch.autograd.grad(loss,weight)[0];norm=gradient.norm()
                    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                        raise InvalidObservationGeometry('Nonfinite support loss or gradient')
                    if cfg['inner_clip'] is not None:
                        gradient=gradient*(cfg['inner_clip']/norm.clamp_min(1e-12)).clamp(max=1.)
                    trace.append(dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm.detach()),
                                      weight_norm_before=float(weight.detach().norm()),support=details))
                    weight=(weight-cfg['inner_lr']*gradient).detach().requires_grad_(True)
                    if not torch.isfinite(weight).all():raise InvalidObservationGeometry('Nonfinite fast weight')
                    del loss,gradient
                except (InvalidObservationGeometry,torch.cuda.OutOfMemoryError) as exc:
                    reason=str(exc);exc.__traceback__=None;gc.collect();torch.cuda.empty_cache()
            if step in STEPS:
                pred=base
                if reason is None:
                    try:
                        with torch.no_grad():pred,_=a.generate(cache['final'],weight)
                        if not torch.isfinite(pred.mesh_world).all():raise InvalidObservationGeometry('Nonfinite prediction')
                        if not torch.equal(pred.root_world,base.root_world):raise RuntimeError('Frozen root changed')
                    except (InvalidObservationGeometry,torch.cuda.OutOfMemoryError) as exc:
                        reason=str(exc);exc.__traceback__=None;gc.collect();torch.cuda.empty_cache();pred=base
                key=f'{step:02d}';variants[key]=dict(generate_mesh(exporter,pred,ep.targets,output,step),
                    status='fallback_to_baseline' if reason else 'complete',fallback_reason=reason,
                    weight_norm=float(weight.detach().norm()))
                write(output/f'k{step:02d}.json',variants[key])
                write(output/'progress.json',dict(binding=binding,variants=variants,trace=trace,labels_read=False,last_step=step,complete=False))
                print('User DuoMo',observations.clip_id,'step',step,variants[key]['status'],flush=True)
        if any(p._version!=v for p,v in frozen):raise RuntimeError('Frozen backbone changed')
        a.close()
        result=dict(complete=True,binding=binding,labels_read=False,variants=variants,trace=trace,
                    rgb_paths=list(observations.rgb_paths),observations_path=row['observations'],
                    observations_sha256=sha(row['observations']),deployment_mask_path=str(mask),deployment_mask_sha256=sha(mask),
                    input_metadata=row['metadata'],converter=exporter.provenance,frozen_root_exact=True,
                    frozen_backbone_unchanged=True,seconds=time.monotonic()-start,
                    peak_gib=torch.cuda.max_memory_allocated()/1024**3,checkpoint_label='Meta-Historical seed11 final1024',
                    metric_domain='No independent user-video 3D labels; qualitative only; image-metadata camera assumption')
        write(output/'metrics.json',dict(by_step={f'{step:02d}':{} for step in STEPS},framewise={f'{step:02d}':{} for step in STEPS},
              metric_domain=result['metric_domain'],accuracy_metrics_available=False,labels_available=False,
              no_GT_selection_of_online_steps=True,frame_ids=observations.frame_ids.tolist()))
        result['metrics_sha256']=sha(output/'metrics.json');write(receipt,result)
    print('User DuoMo export complete',output,flush=True)

if __name__=='__main__':main()
