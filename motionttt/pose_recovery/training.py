"""Offline second-order basis learning. Label access is isolated to this module."""
import fcntl
import json
import time
from pathlib import Path
import numpy as np
import torch
from .runtime import ROOT, OUT, write, digest, gate, config, rows, adapter
from .engine import adapt
from motionttt.runtime import sha256_file
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.engine import final_training_prediction
from motionttt.ttt.geometry import InvalidObservationGeometry


def offline_target(row, ep):
    from motionttt.data.clip_dataset import load_motion_labels
    from motionttt.losses.observation_recovery import project_world
    from motionttt.observations.raster_occlusion import load_mask, points_in_raster
    label = json.loads((OUT / 'offline_labels.json').read_text())[row['job']['row']['candidate_id']]
    if label['split'] != 'train' or sha256_file(label['labels']) != label['labels_sha256']:
        raise ValueError('Outer targets require bound training labels')
    lab = load_motion_labels(label['labels'], ep.targets.frame_ids.cpu()).to('cuda')
    uv, _, legal = project_world(lab.mesh_world, ep.targets)
    hidden = points_in_raster(uv, load_mask(Path(row['bank']).parent / 'deployment.npz'))
    mask = hidden & legal & lab.label_valid & ep.targets.frame_valid[:, None]
    return lab.mesh_world-lab.root_world[:, None], mask


def presentation_order(items, seed, count):
    # Same video/part sampling sequence across policies and recovery losses.
    groups = {}
    for i, row in enumerate(items):
        j = row['job']
        groups.setdefault(j['source_group'], {}).setdefault(j['row']['source_motion_id'], {}).setdefault(j['part'], []).append(i)
    rng = np.random.default_rng(seed); result = []
    for _ in range(count):
        source = sorted(groups)[int(rng.integers(len(groups)))]
        motions = groups[source]; motion = sorted(motions)[int(rng.integers(len(motions)))]
        parts = motions[motion]; part = ['arm', 'leg'][int(rng.integers(2))]
        choices = sorted(parts[part], key=lambda i: items[i]['job']['row']['candidate_id'])
        result.append(choices[int(rng.integers(len(choices)))])
    return result


def validate_checkpoint(state, cfg, binding):
    if state['config'] != cfg or state['binding'] != binding:
        raise ValueError('Checkpoint configuration/source/input binding mismatch')


def train(name, seed=11, presentations=1024, debug=False):
    p = gate(); cfg = config(name, seed, presentations)
    if p['debug_only'] and not debug:
        raise ValueError('Debug preparation cannot start formal training')
    items = rows(cfg['episode_policy'], True)
    order = presentation_order(items, seed, cfg['max_attempts'])
    binding = dict(plan_sha256=sha256_file(OUT / 'plan.json'), labels_manifest_sha256=sha256_file(OUT / 'offline_labels.json'),
                   index_sha256=sha256_file(OUT / 'episode_index.json'), order_sha256=digest(order),
                   bank_sha256={r['job']['id']:r.get('bank_sha256') for r in items})
    directory = OUT / 'training' / f'{name}_seed{seed}_n{presentations}'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not debug:
            review = json.loads((OUT / 'visual_audit/review.json').read_text())
            if not review['approved'] or not review['actual_image_inspection'] or review['plan_sha256'] != binding['plan_sha256'] or review['index_sha256'] != binding['index_sha256']:
                raise ValueError('Actual current input visual audit required')
            if not all(sha256_file(s['path']) == s['sha256'] for s in review['sheets']):
                raise ValueError('Visual audit media changed')
        a = adapter(); initial = a.basis.clone()
        if cfg['training_mode'] == 'meta':
            a.basis = torch.nn.Parameter(a.basis.clone()); params = [a.basis]
        else:
            static = torch.nn.Parameter(a.initial_weight().detach()); params = [static]
        optimizer = torch.optim.Adam(params, lr=cfg['outer_lr'])
        networks = {'camera': a.provider.model.cs_model, 'world': a.provider.model.ws_model}
        frozen = {(n,k):v.detach().cpu().clone() for n,net in networks.items() for k,v in net.named_parameters()}
        if any(v.requires_grad for net in networks.values() for v in net.parameters()):
            raise ValueError('Both pretrained generation models must be frozen')
        latest = directory / 'resume.pt'; begin = 0; trace = []; logger = None; previous_seconds = 0.
        if latest.exists():
            if sha256_file(latest) != json.loads(latest.with_suffix('.json').read_text())['sha256']:
                raise ValueError('Checkpoint checksum mismatch')
            state = torch.load(latest, map_location='cuda', weights_only=True)
            validate_checkpoint(state, cfg, binding)
            previous_seconds = state.get('training_seconds',0.)
            with torch.no_grad():
                a.basis.copy_(state['basis'])
                if cfg['training_mode'] == 'static': static.copy_(state['static'])
            optimizer.load_state_dict(state['optimizer']); begin = state['step']; trace = state['trace']
            torch.set_rng_state(state['torch_rng'].cpu()); torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        else:
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        if not debug:
            from motionttt.tracking.experiment_log import ExperimentLogger
            logger = ExperimentLogger(directory, cfg, mode='online', project='MotionTTT', entity='zihao-wu', run_id=f'pose-v3-{OUT.name}-{name}-{seed}-{presentations}')
        start = time.perf_counter()
        updates = sum(t['optimizer_updated'] for t in trace)
        for step in range(begin, cfg['max_attempts']):
            if updates >= presentations: break
            row = items[order[step]]; optimizer.zero_grad(set_to_none=True)
            reason = row.get('reason') if row['status'] == 'input_failure' else None
            loss = None; inner = []; norm = 0.; updated = False
            if reason is None:
                ep, cache = load_inputs(row); gt, mask = offline_target(row, ep)
                if not mask.any(): reason = 'No valid independently labeled hidden points'
                if reason is None:
                    try:
                        weight, inner = adapt(a, cache, ep, cfg, meta=True) if cfg['training_mode'] == 'meta' else (static, [])
                        pred = final_training_prediction(a, cache['final'], weight)
                        frozen_root = torch.einsum('n,tnc->tc', cache['final']['root_weights'], cache['final']['baseline_mesh'])
                        if not torch.equal(pred.root_world, frozen_root):
                            raise RuntimeError('Outer sampling changed frozen root')
                        loss = (torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean()
                        loss.backward()
                        if any(v.grad is None or not torch.isfinite(v.grad).all() for v in params):
                            raise FloatingPointError('Missing/nonfinite offline outer gradient')
                        norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['outer_clip']))
                        optimizer.step(); updated = True; updates += 1
                        if any(not torch.isfinite(v).all() for v in params):
                            raise FloatingPointError('Nonfinite trained parameter')
                    except InvalidObservationGeometry as exc:
                        reason = str(exc)
                del ep, cache, gt, mask
            record = dict(step=step+1, effective_updates=updates, condition_id=row['job']['id'], loss_m=float(loss.detach()) if loss is not None else None,
                          outer_gradient_norm=norm, optimizer_updated=updated, no_update_reason=reason,
                          basis_relative_change=float((a.basis.detach()-initial).norm()/initial.norm()), inner=inner)
            trace.append(record)
            if logger: logger.log({k:v for k,v in record.items() if isinstance(v,(float,int))}, step+1)
            print(name, step+1, record['loss_m'], norm, updated, flush=True)
            if (step+1)%32 == 0 or (updated and (updates % 32 == 0 or updates == presentations)):
                state = dict(config=cfg, binding=binding, step=step+1, basis=a.basis.detach().cpu(),
                             static=None if cfg['training_mode']=='meta' else static.detach().cpu(), optimizer=optimizer.state_dict(),
                             trace=trace, training_seconds=previous_seconds+time.perf_counter()-start, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
                tmp = latest.with_suffix('.partial'); torch.save(state, tmp); tmp.replace(latest)
                write(latest.with_suffix('.json'), dict(sha256=sha256_file(latest), step=step+1))
                if updates == presentations:
                    torch.save(state, directory / 'final.pt')
            if loss is not None: del loss
            if 'weight' in locals(): del weight
            if 'pred' in locals(): del pred
        if updates != presentations:
            raise RuntimeError(f'Effective update budget incomplete: {updates}/{presentations}; {len(trace)} attempts')
        if not (directory/'final.pt').exists():
            torch.save(state, directory/'final.pt')
        if not all(torch.equal(v.detach().cpu(), frozen[n,k]) for n,net in networks.items() for k,v in net.named_parameters()):
            raise RuntimeError('Frozen backbone changed during outer training')
        write(directory / 'receipt.json', dict(complete=True, debug_only=debug, config=cfg, binding=binding,
              optimizer_updates=updates, presentations=len(trace), requested_optimizer_updates=presentations,
              checkpoint_sha256=sha256_file(directory / 'final.pt'), trace=trace, frozen_backbone_unchanged=True,
              seconds=previous_seconds+time.perf_counter()-start, resumed_this_invocation=begin>0, peak_memory_gib=torch.cuda.max_memory_allocated()/2**30))
        if logger: logger.close()
        a.close()
    return directory / 'final.pt'
