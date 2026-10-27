"""Label-free DuoMo fast-weight horizon diagnostic, with strict continuation.

The trajectory starts at W=0 and always uses the two previously sealed RGB
supports, the formal seed11 basis, and the original SGD/50-step sampler.  This
process never reads labels or decides a stopping horizon from evaluation.
"""
import argparse
import copy
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import export_demo_duomo as demo
import ttt_horizon_common as common


def actual_updates(trace):
    return sum(bool(item.get('successful_update', False)) for item in trace)


def verify_prediction(output, k):
    """Never replace an already sealed prediction with new bytes."""
    path = output / f'k{k:02d}.npz'
    sidecar = path.with_suffix('.json')
    if not sidecar.exists():
        # An interrupted export can leave complete NPZ bytes before its seal.
        # They have no accepted identity yet and are regenerated atomically.
        return False
    record = demo.read(sidecar)
    expected = record.get('prediction_sha256', record.get('sha256'))
    if expected is None or not path.exists() or demo.sha(path) != expected:
        raise ValueError(f'Sealed prediction checksum mismatch: {path}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-json', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-k', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not 0 <= args.target_k <= 1000 or args.target_k % 10:
        raise ValueError('target-k must be a multiple of 10 between 0 and 1000')
    if not args.device.startswith('cuda'):
        raise ValueError('DuoMo full sampling requires CUDA')
    torch.cuda.set_device(torch.device(args.device))
    common.seed_everything(11)
    case = demo.read(args.case_json)
    os.environ['MOTIONTTT_POSE_RUN'] = case.get('run_id', demo.RUN_ID)
    from motionttt.pose_recovery import runtime as rt
    from motionttt.ttt.inputs import load_inputs
    from motionttt.ttt.geometry import recovery_loss, InvalidObservationGeometry
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.backbones.body_export import BodyExporter
    from motionttt.experiments.gem.inference import forbid_labels

    plan, migration = demo.demo_gate(rt)
    row, observations_path, input_binding = demo.input_row(case, rt.OUT)
    checkpoint = Path(case.get('checkpoint', rt.OUT /
        'training/similarity_historical_seed11_n1024/final.pt'))
    receipt = demo.read(checkpoint.with_name('receipt.json'))
    if (not receipt['complete'] or demo.sha(checkpoint) != receipt['checkpoint_sha256']
            or receipt['optimizer_updates'] != 1024):
        raise ValueError('Formal DuoMo seed11 checkpoint is incomplete or changed')
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    cfg = copy.deepcopy(state['config'])
    if (cfg['inner_steps'] != 3 or cfg['loss_mode'] != 'similarity'
            or cfg['training_mode'] != 'meta' or cfg['seed'] != 11
            or cfg['rank'] != 96 or cfg['inner_lr'] != .006968142606265848):
        raise ValueError('Unexpected formal DuoMo training/online configuration')
    inputs = dict(input_binding, observations_path=str(observations_path),
                  observations_sha256=demo.sha(observations_path),
                  source_compatibility=migration)
    source_files = dict(rt.source_files())
    for name in ('scripts/ttt_horizon_duomo.py', 'scripts/ttt_horizon_common.py',
                 'scripts/export_demo_duomo.py'):
        source_files[name] = demo.sha(ROOT / name)
    binding = common.make_binding('duomo', case,
        dict(cfg, training_inner_steps=3),
        dict(path=str(checkpoint), sha256=demo.sha(checkpoint)), inputs, source_files)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()

    with demo.no_labels(), forbid_labels():
        ep, cache = load_inputs(row, args.device)
        if ep.labels is not None or len(ep.support) != 2:
            raise ValueError('Exactly two sealed label-free supports are required')
        observations = load_observation_bundle(observations_path)
        if not np.array_equal(demo.as_numpy(observations.frame_ids),
                              demo.as_numpy(ep.targets.frame_ids)):
            raise ValueError('Observation/frame identity mismatch')
        input_record = dict(rgb_paths=list(observations.rgb_paths),
            deployment_mask_path=str(Path(row['bank']).parent / 'deployment.npz'),
            observations_path=str(observations_path),
            observations_sha256=demo.sha(observations_path), bank=row['bank'],
            bank_sha256=row['bank_sha256'], cache=row['cache'],
            cache_sha256=row['cache_sha256'], case=case, labels_read=False)
        input_file = output / 'input.json'
        if input_file.exists():
            if demo.read(input_file) != input_record:
                raise ValueError('Saved online input changed')
        else:
            demo.write(input_file, input_record)
        adapter = demo.make_adapter(rt, plan)
        adapter.basis = state['basis'].detach().to(args.device)
        frozen = [(p, p._version) for model in
                  (adapter.provider.model.cs_model, adapter.provider.model.ws_model)
                  for p in model.parameters()]
        if any(p.requires_grad for p, _ in frozen):
            raise ValueError('Frozen backbone contains a trainable parameter')
        original_model = adapter.provider.upstream_root / \
            'data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz'
        historical_alias = ROOT / 'assets/body_models/converter_neutral/SMPLX_NEUTRAL.npz'
        if demo.sha(original_model) != demo.sha(historical_alias):
            raise ValueError('Converter body bytes differ from the released source')
        exporter = BodyExporter(adapter.provider.upstream_root,
                                output / 'conversion_runtime', args.device)
        rt.strict_precision()
        weight, step, trace, failure = common.initialize_or_restore(
            output, binding, adapter.initial_weight(), args.device)
        if step > args.target_k:
            raise ValueError('Requested target precedes the saved trajectory cursor')
        if actual_updates(trace) > step:
            raise ValueError('Invalid actual update count in restored trajectory')
        # Commit W0 before any K0 prediction so interruption during the first
        # export cannot leave predictions without a recoverable trajectory.
        if not (output / 'latest.json').exists():
            common.save_progress(output, binding, weight, step, trace, failure,
                                 checkpoint=True)
        torch.cuda.reset_peak_memory_stats()
        # Native zero-noise DDIM still consumes CUDA RNG while constructing
        # discarded random tensors.  Recreating the frozen baseline after a
        # resume is auxiliary work and must not advance the online RNG stream.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
            baseline, _ = adapter.generate(cache['final'], adapter.initial_weight())
        if not torch.isfinite(baseline.mesh_world).all():
            raise ValueError('Nonfinite frozen baseline')
        if not verify_prediction(output, 0):
            demo.generate_mesh(exporter, baseline, ep.targets, output, 0)
            common.prediction_record(output, binding, 0, True, actual_updates=0)
        with np.load(output / 'k00.npz', allow_pickle=False) as z:
            if not np.array_equal(z['root_world'], demo.as_numpy(baseline.root_world)):
                raise ValueError('Frozen baseline root changed on continuation')

        def checkpoint_prediction(k):
            nonlocal failure
            if verify_prediction(output, k):
                return
            unsealed = output / f'k{k:02d}.npz'
            if unsealed.exists():
                unsealed.unlink()
            start = time.monotonic()
            if failure is None:
                try:
                    with torch.no_grad():
                        prediction, _ = adapter.generate(cache['final'], weight)
                    if not torch.isfinite(prediction.mesh_world).all():
                        raise InvalidObservationGeometry('Nonfinite generated motion')
                    if not torch.equal(prediction.root_world, baseline.root_world):
                        raise RuntimeError('Frozen root differs at update ' + str(k))
                    demo.generate_mesh(exporter, prediction, ep.targets, output, k)
                    del prediction
                except (InvalidObservationGeometry, FloatingPointError,
                        torch.cuda.OutOfMemoryError) as exc:
                    failure = f'{type(exc).__name__}: {exc}'
                    exc.__traceback__ = None
                    gc.collect()
                    torch.cuda.empty_cache()
            if failure is not None:
                common.copy_baseline_prediction(output, binding, k, failure,
                                                actual_updates(trace))
            else:
                common.prediction_record(output, binding, k, True,
                    actual_updates=actual_updates(trace),
                    seconds=time.monotonic() - start)
            print('DUOMO_HORIZON_PREDICTION', case['id'], k,
                  'fallback' if failure else 'ready', flush=True)

        # A crash may have committed W at a checkpoint before its prediction.
        if step and step % 10 == 0:
            checkpoint_prediction(step)
            common.save_progress(output, binding, weight, step, trace, failure,
                                 checkpoint=True)
        while step < args.target_k:
            start = time.monotonic()
            attempted_step = step + 1
            if failure is None:
                try:
                    loss, details = recovery_loss(adapter, cache, ep, weight,
                        cfg['loss_mode'], cfg['chunk_size'])
                    gradient = torch.autograd.grad(loss, weight)[0]
                    norm = gradient.norm()
                    if (not torch.isfinite(loss) or not torch.isfinite(norm)
                            or not torch.isfinite(gradient).all()):
                        raise InvalidObservationGeometry('Nonfinite support objective or gradient')
                    if cfg['inner_clip'] is not None:
                        gradient = gradient * (cfg['inner_clip'] /
                            norm.clamp_min(1e-12)).clamp(max=1.)
                    updated = (weight - cfg['inner_lr'] * gradient).detach()
                    if not torch.isfinite(updated).all():
                        raise InvalidObservationGeometry('Nonfinite fast weight')
                    trace.append(dict(step=attempted_step, loss=float(loss.detach()),
                        gradient_norm=float(norm.detach()),
                        weight_norm=float(updated.norm()),
                        weight_norm_before=float(weight.detach().norm()),
                        seconds=time.monotonic() - start, support=details,
                        successful_update=True, labels_read=False))
                    weight = updated.requires_grad_(True)
                    del loss, gradient, updated
                except (InvalidObservationGeometry, torch.cuda.OutOfMemoryError) as exc:
                    failure = f'{type(exc).__name__}: {exc}'
                    exc.__traceback__ = None
                    trace.append(dict(step=attempted_step, successful_update=False,
                        failure=failure, actual_updates=actual_updates(trace),
                        seconds=time.monotonic() - start, labels_read=False))
                    gc.collect()
                    torch.cuda.empty_cache()
            step = attempted_step
            if step % 10 == 0:
                checkpoint_prediction(step)
            common.save_progress(output, binding, weight, step, trace, failure,
                                 checkpoint=step % 10 == 0)
            print('DUOMO_HORIZON_UPDATE', case['id'], step,
                  'actual', actual_updates(trace), 'failed' if failure else 'ok', flush=True)
        if any(p._version != version for p, version in frozen):
            raise RuntimeError('Frozen backbone mutated')
        if any(p.requires_grad for p, _ in frozen):
            raise RuntimeError('Frozen backbone trainability changed')
        common.finish_online(output, binding, args.target_k, step, trace, failure,
            extra=dict(labels_read=False, frozen_root_exact=True,
                frozen_backbone_unchanged=True, actual_updates=actual_updates(trace),
                seconds=time.monotonic() - begin,
                peak_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                converter=exporter.provenance))
        adapter.close()
    print('DUOMO_HORIZON_COMPLETE', case['id'], step, flush=True)


if __name__ == '__main__':
    main()
