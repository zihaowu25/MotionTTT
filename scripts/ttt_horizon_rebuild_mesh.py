"""Rebuild one sealed horizon NPZ in scratch, accepting byte-identical output only.

No optimization, label reads, sidecar changes or automatic deletion.  By default
an existing original is verified; --restore-missing can atomically restore only
a missing NPZ after its SHA exactly matches the original immutable sidecar.
Real generation is gated on the whole finite experiment being complete.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def json_snapshot(folder, evaluation):
    files = list(folder.glob('*.json')) + list(evaluation.glob('*.json'))
    return {str(p): sha(p) for p in files}


def require_original_json(snapshot):
    for path, expected in snapshot.items():
        assert Path(path).exists() and sha(path) == expected, 'Original JSON changed: ' + path


def accept_candidate(candidate, original, expected_sha, restore_missing=False):
    """CPU-only final gate; never overwrite an existing original, even damaged."""
    candidate, original = Path(candidate), Path(original)
    candidate_sha = sha(candidate)
    if original.exists():
        assert sha(original) == expected_sha, 'Existing original is damaged; refusing to overwrite it'
    assert candidate_sha == expected_sha, 'Rebuilt NPZ is not byte-identical; keep original predictions'
    restored = False
    if restore_missing and not original.exists():
        temporary = original.with_name(original.name + f'.rebuild.{os.getpid()}.partial')
        try:
            shutil.copyfile(candidate, temporary)
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
            assert sha(temporary) == expected_sha
            try:
                # Same-directory hard-link creation is atomic and fails if an
                # original appeared meanwhile.  It cannot overwrite anything.
                os.link(temporary, original)
                restored = True
            except FileExistsError:
                assert sha(original) == expected_sha
        finally:
            temporary.unlink(missing_ok=True)
    return dict(byte_identical=True, candidate_sha256=candidate_sha,
                original_exists=original.exists(), restored_missing_npz=restored,
                existing_original_overwritten=False)


def validate(args):
    """Read all bindings and W on CPU, without creating any CUDA context."""
    import torch
    folder = args.folder.resolve()
    run = folder.parents[2]
    assert folder.parent.parent.name == 'predictions', 'Expected run/predictions/backbone/case folder'
    backbone = folder.parent.name
    assert backbone in ['duomo', 'genmo']
    assert args.step >= 0 and args.step <= 1000 and args.step % 10 == 0
    case_path = args.case_json or run / 'cases' / (folder.name + '.json')
    case, binding, protocol = read(case_path), read(folder / 'binding.json'), read(run / 'protocol.json')
    panel = read(run / 'panel.json')
    assert case == next(c for c in panel['cases'] if c['name'] == folder.name)
    assert case == binding['case'] and backbone == binding['backbone']
    assert sha(run / 'panel.json') == protocol['panel_sha256']
    final = (run / 'execution_complete.json').exists() and read(run / 'execution_complete.json').get('complete') is True
    final = bool(final and read(run / 'summary.json').get('complete') is True)
    assert final or (args.validate_only and args.allow_incomplete), 'Whole run is incomplete; generation/recovery is forbidden'
    for name, expected in binding['source_files'].items():
        assert sha(ROOT / name) == expected, 'Bound algorithm source changed: ' + name
    for name, expected in protocol['source_files'].items():
        assert sha(ROOT / name) == expected, 'Protocol source changed: ' + name
    assert binding['python'] == platform.python_version()
    assert binding['torch'] == torch.__version__ and binding['numpy'] == np.__version__
    checkpoint = binding['checkpoint']
    checkpoint_sha = checkpoint.get('sha256', checkpoint.get('sha'))
    assert checkpoint_sha == protocol['formal_weights'][backbone]['sha256']
    assert sha(checkpoint['path']) == checkpoint_sha
    assert sha(protocol['formal_weights'][backbone]['receipt']) == protocol['formal_weights'][backbone]['receipt_sha256']
    sidecar_path = folder / f'k{args.step:02d}.json'
    sidecar = read(sidecar_path)
    assert sidecar['complete'] and sidecar['step'] == args.step
    assert sidecar['binding_sha256'] == digest(binding) and sidecar['labels_read_online'] is False
    assert sidecar['root_exact'] is True
    original = sidecar_path.with_suffix('.npz')
    if original.exists():
        assert sha(original) == sidecar['prediction_sha256'], 'Existing original NPZ is damaged'
    baseline_path = folder / 'k00.npz'
    baseline_sidecar = read(baseline_path.with_suffix('.json'))
    assert baseline_path.exists(), 'Preserved K0 is required; do not recursively rebuild it'
    assert sha(baseline_path) == baseline_sidecar['prediction_sha256']
    assert baseline_sidecar['binding_sha256'] == digest(binding)
    with np.load(baseline_path, allow_pickle=False) as z:
        baseline_root = z['root_world'].copy()
    evaluation = run / 'evaluation' / backbone / folder.name
    metric = read(evaluation / f'k{args.step:02d}.json')
    assert metric['prediction_sha256'] == sidecar['prediction_sha256']
    assert metric['prediction_receipt_sha256'] == sha(sidecar_path)
    assert metric['case_sha256'] == sha(case_path)
    assert metric['evaluator_sha256'] == protocol['source_files']['scripts/ttt_horizon_evaluate.py']
    weight_path = folder / 'fast_weights' / f'W_step{args.step:04d}.pt'
    state = torch.load(weight_path, map_location='cpu', weights_only=False)
    assert state['binding'] == binding and state['step'] == args.step
    assert tuple(state['weight'].shape) == (512 if backbone == 'duomo' else 1024, 96)
    assert state['weight'].dtype == torch.float32 and torch.isfinite(state['weight']).all()
    if sidecar['status'] == 'ready':
        assert state['failure'] is None and sidecar['actual_updates'] == args.step
    else:
        assert sidecar.get('failure') or sidecar.get('fallback_reason')
        assert sidecar['prediction_sha256'] == baseline_sidecar['prediction_sha256']
    return dict(run=run, folder=folder, backbone=backbone, case=case,
        case_path=case_path, binding=binding, protocol=protocol, sidecar=sidecar,
        original=original, baseline_path=baseline_path, baseline_root=baseline_root,
        state=state, weight_path=weight_path,
        original_json=json_snapshot(folder,evaluation), whole_run_complete=final)


def prepare_device(args):
    """Select only authorized physical GPU2/3, by its current UUID, before CUDA."""
    assert args.physical_gpu in [2, 3]
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name',
                                    '--format=csv,noheader'], text=True).splitlines()
    row = next([part.strip() for part in line.split(',', 2)] for line in lines
               if int(line.split(',', 1)[0]) == args.physical_gpu)
    expected = row[1]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = expected
    else:
        assert visible == expected, 'Expose exactly the selected GPU UUID; GPU0–1 and4–7 are forbidden'
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    assert args.device == 'cuda:0', 'One selected physical device must be addressed as cuda:0'
    import torch
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    return dict(physical_index=args.physical_gpu, uuid=expected, name=row[2])


def process_git_safety():
    """Authorize only bound checkouts for Git queries in this subprocess."""
    count = int(os.environ.get('GIT_CONFIG_COUNT', '0'))
    for path in [ROOT, ROOT.parent/'open-source/DuoMo', ROOT.parent/'open-source/GEM']:
        os.environ[f'GIT_CONFIG_KEY_{count}'] = 'safe.directory'
        os.environ[f'GIT_CONFIG_VALUE_{count}'] = str(path)
        count += 1
    os.environ['GIT_CONFIG_COUNT'] = str(count)


def reconstruct_duomo(context, scratch, device):
    import torch
    import export_demo_duomo as demo
    import ttt_horizon_common as common
    os.environ['MOTIONTTT_POSE_RUN'] = context['case'].get('run_id', demo.RUN_ID)
    from motionttt.pose_recovery import runtime as rt
    from motionttt.ttt.inputs import load_inputs
    from motionttt.backbones.body_export import BodyExporter
    from motionttt.experiments.gem.inference import forbid_labels
    common.seed_everything(11)
    plan, _ = demo.demo_gate(rt)
    row, observations_path, inputs = demo.input_row(context['case'], rt.OUT)
    old_inputs = context['binding']['inputs']
    for key, value in inputs.items():
        assert old_inputs[key] == value, 'DuoMo input binding changed: ' + key
    assert demo.sha(observations_path) == old_inputs['observations_sha256']
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    checkpoint = torch.load(context['binding']['checkpoint']['path'], map_location=device, weights_only=True)
    with demo.no_labels(), forbid_labels():
        episode, cache = load_inputs(row, device)
        assert episode.labels is None and len(episode.support) == 2
        adapter = demo.make_adapter(rt, plan)
        adapter.basis = checkpoint['basis'].detach().to(device)
        frozen = [(p,p._version) for model in (adapter.provider.model.cs_model,adapter.provider.model.ws_model) for p in model.parameters()]
        assert not any(p.requires_grad for p,_ in frozen)
        exporter = BodyExporter(adapter.provider.upstream_root,scratch/'conversion_runtime',device)
        original = read(context['folder']/'online_receipt.json')['extra']['converter']
        for key in ['converter_sha256','body_model_sha256','official_body_identity_verified']:
            assert exporter.provenance[key] == original[key], 'Converter provenance changed: ' + key
        rt.strict_precision()
        common.restore_rng(context['state']['rng'])
        weight = context['state']['weight'].to(device)
        with torch.no_grad():
            prediction,_ = adapter.generate(cache['final'],weight)
        assert np.array_equal(prediction.root_world.detach().cpu().numpy(),context['baseline_root'])
        demo.generate_mesh(exporter,prediction,episode.targets,scratch,context['state']['step'])
        assert all(p._version==version and not p.requires_grad for p,version in frozen)
        adapter.close()


def reconstruct_genmo(context, scratch, device):
    import torch
    import export_demo_genmo as demo
    import gem_meta_formal as formal
    import ttt_horizon_common as common
    from motionttt.experiments.gem import runtime as rt
    from motionttt.experiments.gem.inference import forbid_labels
    common.seed_everything(11)
    rt.precision()
    adapter,_,checkpoint = formal.load_for_evaluation(11)
    assert checkpoint['sha'] == context['binding']['checkpoint']['sha']
    frozen = formal.frozen_state(adapter)
    with forbid_labels():
        episode,receipt,info,_ = demo.load_case(context['case'])
        assert episode is not None and episode['contains_labels'] is False
        inputs = context['binding']['inputs']
        assert info['input_receipt_sha256'] == inputs['receipt_sha256']
        assert receipt['episode_sha256'] == inputs['episode_sha256']
        assert [rt.sha(p) for p in info['support_rasters']] == inputs['support_mask_sha256']
        common.restore_rng(context['state']['rng'])
        weight = context['state']['weight'].to(device)
        demo.export_prediction(adapter,episode,weight,context['state']['step'],
            scratch,context['binding'],context['baseline_root'])
    formal.frozen_check(adapter,frozen)
    adapter.close()


def run_rebuild(args):
    begin = time.time()
    context = validate(args)
    if args.validate_only:
        require_original_json(context['original_json'])
        return dict(validation_only=True,complete=False,byte_identical=None,
            cleanup_allowed=False,gpu_used=False,whole_run_complete=context['whole_run_complete'],
            backbone=context['backbone'],step=args.step,
            weight_sha256=sha(context['weight_path']))
    assert context['whole_run_complete']
    # Hold the same worker lock without changing its content or any sidecar.
    lock = (context['folder']/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    work = args.work_root or context['run']/'rebuild_verification'
    work.mkdir(parents=True,exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=context['backbone']+'_'+context['folder'].name+f'_K{args.step:04d}_',dir=work))
    receipt_path = work/(scratch.name+'.json')
    result = dict(schema='ttt_horizon_mesh_rebuild_v1',complete=False,
        byte_identical=False,cleanup_allowed=False,original_modified=False,
        global_cleanup_authorized=False,
        backbone=context['backbone'],case=context['folder'].name,step=args.step,
        expected_prediction_sha256=context['sidecar']['prediction_sha256'],
        original=str(context['original']),temporary_directory=str(scratch),
        binding_sha256=digest(context['binding']),weight_path=str(context['weight_path']),
        weight_sha256=sha(context['weight_path']),script_sha256=sha(__file__),
        rng_note='Stored W RNG is post-export; deterministic sampling is tested by exact output SHA, not presumed from RNG alone',
        labels_read=False,evaluation_read_for_binding_only=True,
        optimizer_steps=0,started=begin)
    try:
        candidate = scratch/f'k{args.step:02d}.npz'
        if context['sidecar']['status'] != 'ready':
            shutil.copyfile(context['baseline_path'],candidate)
            result.update(gpu_used=False,mode='sealed_baseline_copy_for_declared_fallback')
        else:
            process_git_safety()
            result['gpu'] = prepare_device(args)
            result.update(gpu_used=True,mode='regenerate_from_sealed_A_W_and_native_conditions')
            if context['backbone'] == 'duomo':
                reconstruct_duomo(context,scratch,args.device)
            else:
                reconstruct_genmo(context,scratch,args.device)
        result['candidate_sha256'] = sha(candidate)
        require_original_json(context['original_json'])
        result.update(accept_candidate(candidate,context['original'],
            context['sidecar']['prediction_sha256'],args.restore_missing))
        require_original_json(context['original_json'])
        result.update(complete=True,original_json_unchanged=True,
            cleanup_allowed=True,seconds=time.time()-begin)
        if not args.keep_temp:
            shutil.rmtree(scratch)
            result['temporary_directory_removed'] = True
    except Exception as exc:
        result.update(complete=True,byte_identical=False,cleanup_allowed=False,
                      error=repr(exc),seconds=time.time()-begin,
                      temporary_directory_preserved=True)
        try:
            require_original_json(context['original_json'])
            result['original_json_unchanged'] = True
        except Exception as changed:
            result['original_json_unchanged'] = False
            result['json_error'] = repr(changed)
        write(receipt_path,result)
        raise RuntimeError('Rebuild rejected; originals retained; receipt: '+str(receipt_path)) from exc
    write(receipt_path,result)
    return dict(result,receipt=str(receipt_path))


def cpu_test(run):
    tests=[]
    with tempfile.TemporaryDirectory(prefix='ttt_rebuild_cpu_') as name:
        folder=Path(name);original=folder/'original.npz';candidate=folder/'candidate.npz'
        values=dict(vertices_world=np.zeros((2,5,3),np.float32),root_world=np.zeros((2,3),np.float32))
        np.savez_compressed(original,**values);np.savez_compressed(candidate,**values)
        expected=sha(original);assert sha(candidate)==expected
        before=original.stat().st_mtime_ns
        result=accept_candidate(candidate,original,expected,True)
        assert result['byte_identical'] and not result['restored_missing_npz'] and original.stat().st_mtime_ns==before
        tests.append('npz_bytes_deterministic_and_existing_original_not_overwritten')
        original.unlink()
        result=accept_candidate(candidate,original,expected,True)
        assert result['restored_missing_npz'] and sha(original)==expected
        tests.append('missing_npz_restored_atomically_after_exact_sha')
        with candidate.open('ab') as stream:stream.write(b'corruption')
        try:accept_candidate(candidate,original,expected,True)
        except AssertionError:tests.append('candidate_sha_mismatch_rejected_original_preserved')
        else:raise AssertionError('Different bytes accepted')
        marker=folder/'k50.json';write(marker,dict(original=True));snapshot={str(marker):sha(marker)}
        write(marker,dict(original=False))
        try:require_original_json(snapshot)
        except AssertionError:tests.append('sidecar_modification_detected')
        else:raise AssertionError('Changed sidecar accepted')
    receipt=dict(scope='Synthetic CPU byte/atomic-write tests only; no model reconstruction tested',
                 passed=True,tests=tests,gpu_used=False,real_mesh_byte_identity_verified=False,
                 cleanup_allowed=False,script_sha256=sha(__file__))
    write(Path(run)/'preflight/rebuild_mesh_cpu_tests.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--case-json',type=Path)
    parser.add_argument('--step',type=int)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--physical-gpu',type=int,choices=[2,3],default=2)
    parser.add_argument('--work-root',type=Path)
    parser.add_argument('--restore-missing',action='store_true')
    parser.add_argument('--keep-temp',action='store_true')
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--allow-incomplete',action='store_true')
    parser.add_argument('--cpu-test',action='store_true')
    parser.add_argument('--run',type=Path,default=ROOT/'assets/runs/ttt_horizon_v1')
    args=parser.parse_args()
    if args.cpu_test:
        print(json.dumps(cpu_test(args.run),indent=2));return
    if args.folder is None or args.step is None:
        parser.error('--folder and --step are required unless --cpu-test is selected')
    if args.allow_incomplete and not args.validate_only:
        parser.error('--allow-incomplete is permitted only with --validate-only')
    if args.restore_missing and args.validate_only:
        parser.error('--restore-missing cannot be combined with --validate-only')
    print(json.dumps(run_rebuild(args),indent=2))


if __name__=='__main__':
    main()
