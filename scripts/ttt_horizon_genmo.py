"""Long-horizon, label-free GENMO TTT on fixed audited support inputs.

The same final Meta basis is held fixed while a single video-specific W trajectory
is resumed up to the requested horizon. Ten-step predictions are immutable; no
3D label loader, metric-based stopping, cap, clipping or learning-rate change is
used by this entry point.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import numpy as np
import torch

from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import AdaptationFailure
import export_demo_genmo as demo
import gem_meta_formal as formal
from ttt_horizon_common import (
    make_binding, initialize_or_restore, save_progress,
    prediction_record, finish_online, copy_baseline_prediction, seed_everything,
)


def _successful_updates(trace, through=None):
    return sum(bool(row.get('optimizer_updated', False)) for row in trace
               if through is None or int(row['step']) <= through)


def _prediction(a, episode, weight, k, output, binding, baseline_root,
                trace, failure):
    """Use native full-body export and seal explicit horizon metadata."""
    started = time.monotonic()
    if failure:
        assert k > 0 and baseline_root is not None
        copy_baseline_prediction(
            output, binding, k, failure, _successful_updates(trace, k),
        )
        return baseline_root
    baseline_root = demo.export_prediction(
        a, episode, None if failure else weight, k, output, binding,
        baseline_root, fallback=failure,
    )
    prediction_record(
        output, binding, k, root_exact=True,
        status='fallback' if failure else 'ready', failure=failure,
        actual_updates=_successful_updates(trace, k),
        seconds=time.monotonic() - started,
    )
    return baseline_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-json', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--target-k', required=True, type=int)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not 10 <= args.target_k <= 1000 or args.target_k % 10:
        parser.error('--target-k must be a multiple of 10 in [10, 1000]')
    device = torch.device(args.device)
    if device.type != 'cuda':
        parser.error('Full FP32 GENMO horizon inference requires a CUDA device')
    if device.index is not None:
        torch.cuda.set_device(device)
    seed_everything(11)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    desc = demo.read(args.case_json)
    rt.precision()
    a, original_config, checkpoint = formal.load_for_evaluation(11)
    # Keep the trajectory binding independent of this invocation's stop horizon,
    # so a sealed K50 run can later continue to K100/K1000 without changing W.
    config = dict(original_config, trajectory_max_k=1000,
                  export_every=10, training_inner_steps=3,
                  horizon_policy='fixed supports, constant SGD, sequential prefixes')
    assert config['inner_steps'] == 3
    assert a.visible_weight == 1.0 and a.steps == 50
    assert config['loss_mode'] == 'similarity'
    assert config['inner_lr'] == .03 and config.get('inner_clip') is None
    frozen = formal.frozen_state(a)
    with forbid_labels():
        episode, input_receipt, info, _ = demo.load_case(desc)
    assert episode is not None, 'Audited input is unavailable'
    assert episode.get('contains_labels') is False
    assert len(episode['supports']) == 2, 'Exactly two fixed support views are required'
    assert len(input_receipt.get('support', [])) == 2
    sources = dict(formal.sources())
    for path in [Path(__file__), Path(demo.__file__),
                 ROOT / 'scripts/ttt_horizon_common.py']:
        sources[str(path.relative_to(ROOT))] = rt.sha(path)
    inputs = dict(
        descriptor_sha256=rt.sha(args.case_json),
        receipt_sha256=info['input_receipt_sha256'],
        episode_sha256=input_receipt['episode_sha256'],
        pixel_sha256=input_receipt.get('pixel_sha256'),
        supports=input_receipt['support'],
        support_mask_sha256=[rt.sha(p) for p in info['support_rasters']],
        frame_ids=episode['frame_ids'].tolist(),
        timestamps=episode['timestamps'].tolist(),
        observation_view=episode.get('observation_view'),
        labels_read_online=False,
    )
    binding = make_binding('genmo', desc, config, checkpoint, inputs, sources)
    initial_weight = a.initial_weight()
    weight, step, trace, failure = initialize_or_restore(
        output, binding, initial_weight, device,
    )
    if step > args.target_k:
        raise ValueError('Requested horizon is below the existing continuous trajectory')
    assert tuple(weight.shape) == tuple(initial_weight.shape)
    assert torch.isfinite(weight).all()
    rt.write(output / 'input.json', dict(
        **info, frame_ids=episode['frame_ids'].tolist(),
        timestamps=episode['timestamps'].tolist(),
        image_size=episode['image_size'].tolist(),
        observation_view=episode.get('observation_view'),
        original_real_occlusion_retained=True,
        reextract_support_rgb_verified_by_input_receipt=True,
        labels_read_online=False,
    ))
    begin = time.monotonic()
    if step == 0:
        save_progress(output, binding, weight, 0, trace, failure, checkpoint=True)
    baseline_root = _prediction(
        a, episode, None, 0, output, binding, None, [], None,
    )
    if step > 0 and step % 10 == 0:
        # A crash can occur after saving W but before sealing its body export.
        baseline_root = _prediction(
            a, episode, weight, step, output, binding, baseline_root,
            trace, failure,
        )
        save_progress(output, binding, weight, step, trace, failure, checkpoint=True)
    while step < args.target_k:
        started = time.monotonic()
        row = dict(step=step + 1, loss=None, gradient_norm=None,
                   weight_norm=float(weight.detach().norm()),
                   optimizer_updated=False, labels_read_online=False)
        if failure is None:
            loss = grad = candidate = None
            try:
                with forbid_labels():
                    loss, details = a.support_loss(episode, weight, config['loss_mode'])
                    if not bool(torch.isfinite(loss)):
                        raise AdaptationFailure('Nonfinite support objective')
                    grad = torch.autograd.grad(loss, weight)[0]
                    norm = grad.norm()
                    if not bool(torch.isfinite(grad).all() and torch.isfinite(norm)):
                        raise AdaptationFailure('Nonfinite support gradient')
                    candidate = (weight - config['inner_lr'] * grad).detach()
                    if not bool(torch.isfinite(candidate).all()):
                        raise AdaptationFailure('Nonfinite fast weights')
                    weight = candidate.requires_grad_(True)
                    row.update(loss=float(loss.detach()), gradient_norm=float(norm),
                               weight_norm=float(weight.detach().norm()),
                               optimizer_updated=True, supportdetails=details)
            except (AdaptationFailure, torch.cuda.OutOfMemoryError) as exc:
                failure = str(exc)
                exc.__traceback__ = None
                row.update(failure=failure, fallback='frozen baseline from this step onward')
                gc.collect()
                torch.cuda.empty_cache()
            finally:
                del loss, grad, candidate
        else:
            row.update(failure=failure, fallback='frozen baseline; no further optimizer update')
        step += 1
        row.update(seconds=time.monotonic() - started)
        trace.append(row)
        save_progress(output, binding, weight, step, trace, failure, checkpoint=False)
        if step % 10 == 0:
            try:
                baseline_root = _prediction(
                    a, episode, weight, step, output, binding, baseline_root,
                    trace, failure,
                )
            except (AdaptationFailure, torch.cuda.OutOfMemoryError) as exc:
                failure = str(exc)
                exc.__traceback__ = None
                trace[-1]['prediction_failure'] = failure
                trace[-1]['fallback'] = 'frozen baseline from this export onward'
                gc.collect()
                torch.cuda.empty_cache()
                save_progress(output, binding, weight, step, trace, failure,
                              checkpoint=False)
                baseline_root = _prediction(
                    a, episode, None, step, output, binding, baseline_root,
                    trace, failure,
                )
            save_progress(output, binding, weight, step, trace, failure, checkpoint=True)
        rt.write(output / 'status.json', dict(
            step=step, target_k=args.target_k,
            actual_updates=_successful_updates(trace),
            failure=failure, complete=False,
            seconds=time.monotonic() - begin,
        ))
        print(json.dumps(dict(step=step, target_k=args.target_k, **{
            key: value for key, value in row.items() if key != 'step'
        })), flush=True)
    formal.frozen_check(a, frozen)
    finish_online(
        output, binding, args.target_k, step, trace, failure,
        extra=dict(actual_updates=_successful_updates(trace),
                   labels_read_online=False, root_exact=True,
                   frozen_parameters_unchanged=True,
                   full_sampling_steps=50, seed=11,
                   training_outer_updates=checkpoint['updates'],
                   training_inner_steps=3,
                   seconds=time.monotonic() - begin),
    )
    a.close()


if __name__ == '__main__':
    main()
