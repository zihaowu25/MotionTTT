"""Real-input invariant checks and visual inputs; no automated visual approval."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from .runtime import ROOT, OUT, gate, rows, adapter, config, write
from .engine import adapt, predict
from motionttt.runtime import sha256_file
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.geometry import recovery_loss, recovery_residual, InvalidObservationGeometry
from motionttt.observations.raster_occlusion import load_mask


def contacts():
    from motionttt.data.clip_dataset import load_observation_bundle
    sheets = []
    for row in rows():
        if row['status'] == 'input_failure': continue
        ep, _ = load_inputs(row, 'cpu')
        obs = load_observation_bundle(row['job']['row']['observations'])
        folder = Path(row['bank']).parent; masks = [load_mask(folder / 'deployment.npz')]
        masks += [masks[0] | load_mask(folder / f'support_{i}.npz') for i in range(len(ep.support))]
        panels = []
        for i, mask in enumerate(masks):
            active = np.flatnonzero(mask.any((1,2)))
            for frame in (active[0],active[len(active)//2],active[-1]):
                image = cv2.imread(str(obs.rgb_paths[frame])); image[mask[frame]] = 0
                points = ep.targets.uv[frame].numpy(); allowed = ep.O[frame] if i == 0 else ep.support[i-1].task.context.allowed[frame]
                for x,y in points[allowed.numpy()]:
                    cv2.circle(image,(round(float(x)),round(float(y))),1,(0,220,0),-1)
                tile = np.full((224,288,3),245,np.uint8); tile[32:] = cv2.resize(image,(288,192))
                cv2.putText(tile,f'{"D" if i==0 else "D+S"+str(i-1)} f{frame}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
                panels.append(tile)
        sheet = np.concatenate([np.concatenate(panels[i:i+3],axis=1) for i in range(0,len(panels),3)],axis=0)
        path = OUT / 'visual_audit' / (row['job']['id']+'.jpg'); path.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(path),sheet): raise RuntimeError('Contact image write failed')
        sheets.append(dict(path=str(path),sha256=sha256_file(path),bank_sha256=row['bank_sha256']))
    write(OUT / 'visual_audit/export.json', dict(plan_sha256=sha256_file(OUT/'plan.json'),
          index_sha256=sha256_file(OUT/'episode_index.json'),sheets=sheets,actual_image_inspection=False,approved=False))
    return sheets


def invariants():
    gate(); a = adapter(); row = next(r for r in rows('historical',True) if r['status']=='ready')
    ep, cache = load_inputs(row); cfg = config('similarity_historical')
    networks = {'camera':a.provider.model.cs_model,'world':a.provider.model.ws_model}
    frozen = {(n,k):v.detach().cpu().clone() for n,net in networks.items() for k,v in net.named_parameters()}
    base,_ = a.generate(cache['final'], a.initial_weight())
    error = float((base.mesh_world-cache['final']['baseline_mesh']).abs().max())
    if error >= 1e-5: raise AssertionError(f'Zero-step cache error {error}')
    basis = a.basis.clone(); a.basis = a.basis*2
    zero,_ = a.generate(cache['final'],a.initial_weight()); a.basis = basis
    if not torch.equal(base.mesh_world,zero.mesh_world): raise AssertionError('Basis changes zero-step output')
    grads = []; losses = []
    for chunk in (1,2):
        w = a.initial_weight(); loss,_ = recovery_loss(a,cache,ep,w,cfg['loss_mode'],chunk)
        grads.append(torch.autograd.grad(loss,w)[0].detach()); losses.append(float(loss.detach()))
    relative = float((grads[0]-grads[1]).norm()/grads[0].norm().clamp_min(1e-12))
    if abs(losses[0]-losses[1]) > 1e-6 or relative > 5e-4:
        raise AssertionError(f'Batch/chunk gradient mismatch {relative}, {losses}')
    one = dict(cfg,inner_steps=1)
    w1,t1 = adapt(a,cache,ep,one); w2,t2 = adapt(a,cache,ep,one)
    if not torch.equal(w1,w2) or t1[0]['weight_norm_before'] != 0 or t2[0]['weight_norm_before'] != 0:
        raise AssertionError('Per-video reset failed')
    pred,_ = a.generate(cache['final'],w1)
    if not torch.equal(pred.root_world,base.root_world) or not torch.equal(pred.root_step,base.root_step):
        raise AssertionError('Frozen root contract failed')
    import dataclasses
    empty = dataclasses.replace(ep,support=[])
    _,fallback,info = predict(a,cache,empty,one)
    if info['status'] != 'fallback' or not torch.equal(fallback.mesh_world,base.mesh_world):
        raise AssertionError('No-support fallback failed')
    target = ep.support[0].target_mask
    try:
        recovery_residual(pred,ep.targets,torch.zeros_like(target),target,'similarity')
    except InvalidObservationGeometry:
        rejected = True
    else: raise AssertionError('Missing anchors not rejected')
    from .training import validate_checkpoint
    try: validate_checkpoint(dict(config=cfg,binding={}),dict(cfg,inner_steps=5),{})
    except ValueError: resume_rejected = True
    else: raise AssertionError('Incompatible config accepted')
    if any(v.requires_grad for net in networks.values() for v in net.parameters()) or not all(torch.equal(v.detach().cpu(),frozen[n,k]) for n,net in networks.items() for k,v in net.named_parameters()):
        raise AssertionError('Pretrained weights changed')
    write(OUT/'debug/invariants.json',dict(complete=True,zero_error=error,basis_zero_output_equal=True,
          batch_chunk_gradient_relative_error=relative,chunk_losses=losses,reset_equal=True,roots_equal=True,
          no_support_fallback=True,missing_anchor_rejected=rejected,resume_mismatch_rejected=resume_rejected,
          backbone_frozen=True,plan_sha256=sha256_file(OUT/'plan.json'),bank_sha256=row['bank_sha256']))
    a.close(); print('invariants passed',relative,flush=True)
