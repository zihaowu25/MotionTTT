"""Finite label-free DuoMo demo export at a shared 0/3/5/10/20 update trajectory.

All label reads are confined to offline_metrics(), called only after prediction
files and their label-free receipt have been sealed. No existing protocol code
or checkpoint is modified.
"""
import argparse
import ast
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
STEPS = (0, 3, 5, 10, 20)
RUN_ID = 'formal_paper_20261009_v2'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    from motionttt.paths import rebase_dataset_references
    return rebase_dataset_references(json.loads(Path(path).read_text()))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def savez(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


@contextmanager
def no_labels():
    import motionttt.data.clip_dataset as clips
    original = clips.load_motion_labels
    def forbidden(*args, **kwargs):
        raise RuntimeError('3D label reading forbidden during demo adaptation')
    clips.load_motion_labels = forbidden
    try:
        yield
    finally:
        clips.load_motion_labels = original


def demo_gate(rt):
    """Explicit source migration: exact path-only edits, unrelated GEM additions."""
    plan = json.loads((rt.OUT / 'plan.json').read_text())
    current = rt.source_files()
    approved = {
        'motionttt/ttt/inputs.py': [
            ('from motionttt.runtime import sha256_file',
             'from motionttt.runtime import sha256_file\nfrom motionttt.paths import rebase_dataset_references'),
            ("def load_inputs(row,device='cuda'):\n",
             "def load_inputs(row,device='cuda'):\n    row=rebase_dataset_references(row)\n")],
        'motionttt/data/episode_bank.py': [
            ('from dataclasses import fields',
             'from dataclasses import fields\nfrom motionttt.paths import rebase_dataset_references'),
            (" state=torch.load(path,map_location='cpu',weights_only=True)\n",
             " state=torch.load(path,map_location='cpu',weights_only=True)\n state['metadata']=rebase_dataset_references(state['metadata'])\n if expected_metadata is not None:expected_metadata=rebase_dataset_references(expected_metadata)\n")],
        'motionttt/backbones/external_rgb_extractor.py': [
            ('project_root.parent / "datasets"', 'project_root.parent / "datasets" / "MotionTTT"')],
        'scripts/prepare_paper_ttt.py': [
            ("datasets/BEDLAM/prepared", "datasets/MotionTTT/BEDLAM/prepared")]
    }
    additions = {
        'motionttt/ttt/objectives.py': '7df23289e84863eb90a58e21b1984fcb25e3d2102a7faf01ab15115598727dc2',
        'motionttt/ttt/episodic.py': 'f85ca7b45f35c028e090539eccf754477bed56ee558280a54fa9d728e2f14db3',
        'motionttt/ttt/fast_weights.py': 'd122d164dfb408a82011477aa11e0079c1ff0362f56274d084925169cbaf1c41'}
    migrated = {}
    for name in set(current) | set(plan['source_files']):
        old = plan['source_files'].get(name)
        if current.get(name) == old:
            continue
        if old is None and additions.get(name) == current.get(name):
            migrated[name] = dict(old=None, new=current[name], reason='GEM-only addition; not imported by DuoMo exporter')
            continue
        if name not in approved:
            raise ValueError('Unapproved scientific source change: ' + name)
        previous = subprocess.check_output(['git', '-C', str(ROOT), 'show', '92ffced:' + name])
        if hashlib.sha256(previous).hexdigest() != old:
            raise ValueError('Historical source is not the sealed file: ' + name)
        expected = previous.decode()
        for before, after in approved[name]:
            if expected.count(before) != 1:
                raise ValueError('Path migration replacement is not unique: ' + name)
            expected = expected.replace(before, after)
        if (ROOT / name).read_text() != expected:
            raise ValueError('Source changed beyond exact dataset path migration: ' + name)
        migrated[name] = dict(old=old, new=current[name], reason='Exact dataset relocation changes only')
    design = rt.OUT / 'protocol/design_bound.txt'
    checks = [('frontend_sha256', rt.OUT / 'frontend.json'), ('design_sha256', design),
              ('experiment_sha256', rt.OUT / 'protocol/experiment_bound.txt')]
    for key, path in checks:
        if sha(path) != plan[key]:
            raise ValueError('Sealed protocol changed: ' + key)
    return plan, dict(type='demo_path_compatibility_v1', original_plan_sha256=sha(rt.OUT / 'plan.json'),
                      checked_original_commit='92ffced', allowed_differences=migrated,
                      original_inference_algorithm_unchanged=True)


def make_adapter(rt, plan):
    from motionttt.paths import ProjectPaths
    from motionttt.workflow import provider_from_config
    from motionttt.backbones.diffusion_adapter import DiffusionAdapter
    cfg = read(rt.OUT / 'frontend.json')
    a = DiffusionAdapter(provider_from_config(cfg, ProjectPaths.load(), torch.device('cuda')),
                         rank=96, seed=20261005)
    rt.strict_precision()
    actual = a.provider.fingerprint()
    expected = plan['backbone']
    if any(actual[k] != expected[k] for k in ['resources', 'upstream_commit']):
        raise ValueError('Pretrained DuoMo fingerprint changed')
    if a.provider.steps != 50:
        raise ValueError('Full 50-step sampling required')
    return a


def input_row(case, run):
    dataset = case.get('dataset', case.get('kind'))
    if dataset == 'bedlam':
        rows = read(run / 'episode_index.json')
        found = [r for r in rows if r['job']['id'] == case['id']]
        if len(found) != 1:
            raise ValueError('BEDLAM case must match exactly one sealed row')
        row = found[0]
        receipt_path = Path(row['bank']).parent / 'receipt.json'
        observation_path = Path(row['job']['row']['observations'])
        input_binding = dict(episode_index_sha256=sha(run / 'episode_index.json'),
                             id=case['id'], bank_sha256=row['bank_sha256'],
                             cache_sha256=row['cache_sha256'])
    elif dataset == 'emdb':
        receipt_path = Path(case.get('input_receipt', ROOT /
            'assets/preparation/emdb_mirror_20261010/online_evaluation_v1' / case['id'] / 'receipt.json'))
        row = read(receipt_path)
        if row.get('labels_read') is not False:
            raise ValueError('EMDB input not declared label-free')
        review_path = receipt_path.parent / 'visual_audit/review.json'
        review = read(review_path)
        if not review.get('approved') or not review.get('actual_image_inspection'):
            raise ValueError('EMDB input lacks actual image review')
        if sha(receipt_path.parent / 'visual_audit/export.json') != review['export_sha256']:
            raise ValueError('EMDB input review changed')
        for sheet in review['sheets']:
            if sha(sheet['path']) != sheet['sha256']:
                raise ValueError('Reviewed EMDB sheet changed')
        observation_path = receipt_path.parent / 'observations.npz'
        input_binding = dict(input_receipt_sha256=sha(receipt_path),
                             input_review_sha256=sha(review_path),
                             bank_sha256=row['bank_sha256'], cache_sha256=row['cache_sha256'])
    else:
        raise ValueError('dataset must be bedlam or emdb')
    if row['status'] == 'input_failure':
        raise ValueError('Selected input unavailable: ' + row.get('reason', 'unknown'))
    return row, observation_path, input_binding


def as_numpy(tensor):
    return tensor.detach().cpu().numpy()


def finite_arrays(values):
    return all(np.isfinite(x).all() for x in values.values()
               if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.number))


def generate_mesh(exporter, prediction, targets, output, step):
    parts = []
    for start in range(0, len(prediction.mesh_world), 32):
        parts.append({k: v.detach().cpu() for k, v in
                      exporter.convert(prediction.mesh_world[start:start+32]).items()})
    arrays = {k: as_numpy(parts[0][k] if k == 'faces' else torch.cat([p[k] for p in parts]))
              for k in parts[0]}
    arrays.update(root_world=as_numpy(prediction.root_world),
                  sparse_world=as_numpy(prediction.mesh_world),
                  centered_sparse=as_numpy(prediction.centered_mesh),
                  frame_ids=as_numpy(targets.frame_ids), timestamps=as_numpy(targets.timestamps),
                  K=as_numpy(targets.K), T_camera_from_world=as_numpy(targets.T_camera_from_world))
    if not finite_arrays(arrays):
        raise FloatingPointError('Nonfinite exported mesh')
    path = output / f'k{step:02d}.npz'
    savez(path, **arrays)
    return dict(path=path.name, sha256=sha(path), step=step,
                frames=len(arrays['frame_ids']), vertices=len(arrays['vertices_world'][0]))


def summarize_frames(errors, masks):
    totals = {}
    frames = {}
    for name, mask in masks.items():
        mask = np.asarray(mask, bool)
        totals[name] = float(errors[mask].mean()) if mask.any() else None
        frames[name] = [float(e[m].mean()) if m.any() else None
                        for e, m in zip(errors, mask)]
    return totals, frames


def offline_metrics(case, row, ep, run, output):
    """Post-seal evaluation; labels never enter adaptation or checkpoint choice."""
    from motionttt.data.clip_dataset import load_motion_labels
    from motionttt.losses.observation_recovery import project_world
    from motionttt.observations.raster_occlusion import load_mask, points_in_raster
    dataset = case.get('dataset', case.get('kind'))
    predictions = {}
    for step in STEPS:
        with np.load(output / f'k{step:02d}.npz', allow_pickle=False) as z:
            predictions[step] = {k: z[k].copy() for k in
                                 ['vertices_world', 'root_world', 'frame_ids', 'timestamps']}
    by_step, framewise = {}, {}
    if dataset == 'bedlam':
        label = read(run / 'offline_labels.json')[row['job']['row']['candidate_id']]
        if sha(label['labels']) != label['labels_sha256']:
            raise ValueError('BEDLAM sparse label changed')
        lab = load_motion_labels(label['labels'], ep.targets.frame_ids.cpu())
        full_file = Path(label['labels']).parent.parent / 'full_labels' / Path(label['labels']).name
        full_receipt = read(full_file.with_suffix('.json'))
        if sha(full_file) != full_receipt['sha256']:
            raise ValueError('BEDLAM full label changed')
        with np.load(full_file, allow_pickle=False) as z:
            full = z['vertices_world'].copy()
            faces = z['faces'].copy()
            if not np.array_equal(z['frame_ids'], as_numpy(ep.targets.frame_ids)):
                raise ValueError('BEDLAM GT time identity differs')
        roots = as_numpy(lab.root_world)
        targets = ep.targets.to('cpu')
        uv, _, legal = project_world(torch.as_tensor(full), targets)
        raster = load_mask(Path(row['bank']).parent / 'deployment.npz')
        covered = points_in_raster(uv, raster).numpy()
        valid = as_numpy((targets.frame_valid & lab.label_valid.any(1))[:, None]).repeat(full.shape[1], 1)
        legal = legal.numpy()
        masks = {'PVE_H_Full_mm': covered & legal & valid,
                 'PVE_Clear_Full_mm': ~covered & legal & valid,
                 'PVE_All_Full_mm': valid}
        for step, p in predictions.items():
            errors = np.linalg.norm((p['vertices_world'] - p['root_world'][:, None]) -
                                    (full - roots[:, None]), axis=-1) * 1000
            by_step[f'{step:02d}'], framewise[f'{step:02d}'] = summarize_frames(errors, masks)
        gt = dict(vertices_world=full, faces=faces, root_world=roots,
                  frame_ids=as_numpy(targets.frame_ids), timestamps=as_numpy(targets.timestamps),
                  K=as_numpy(targets.K), T_camera_from_world=as_numpy(targets.T_camera_from_world))
        domain = 'Controlled RGB deployment mask; root-centered SMPL-X 10475 vertices; H/Clear from GT projection'
        bindings = dict(labels=str(full_file), labels_sha256=sha(full_file),
                        sparse_labels_sha256=sha(label['labels']))
    else:
        import joblib
        data = ROOT.parent / 'datasets/MotionTTT/EMDB/prepared/evaluation_v1' / case['id']
        label_receipt = read(data / 'offline_labels_receipt.json')
        label_file = Path(label_receipt['labels'])
        if sha(label_file) != label_receipt['labels_sha256']:
            raise ValueError('EMDB label checksum differs')
        with np.load(label_file, allow_pickle=False) as z:
            gv, gj = z['vertices_world'].copy(), z['joints_world'].copy()
            good, times = z['good_frames_mask'].astype(bool), z['timestamps'].copy()
            source_ids = z['source_frame_ids'].copy()
            owned = np.zeros(len(good), bool)
            owned[z['local_score_frames']] = True
            # EMDB GT SMPL faces are a separate topology from prediction SMPL-X.
            faces = z['faces'].copy()
        valid = good & owned
        mapfile = ROOT / 'assets/body_models/conversion/smplx2smpl.pkl'
        mapping = np.asarray(joblib.load(mapfile)['matrix'], np.float32).squeeze()
        regfile = ROOT.parent / 'open-source/GEM/gem/utils/body_model/smpl_neutral_J_regressor.pt'
        reg = as_numpy(torch.load(regfile, map_location='cpu', weights_only=True))
        metric_source = run / 'remaining_tables_20261010/helpers/emdb_official/evaluation_metrics.py'
        tree = ast.parse(metric_source.read_text())
        needed = {'align_by_pelvis', 'compute_similarity_transform', 'compute_positional_errors'}
        scope = {'np': np}
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                                     and n.name in needed], type_ignores=[]), str(metric_source), 'exec'), scope)
        for step, p in predictions.items():
            if not np.allclose(p['timestamps'], times, rtol=0, atol=1e-8):
                raise ValueError('EMDB GT timestamps differ')
            pv = np.einsum('vs,tsc->tvc', mapping, p['vertices_world'], optimize=True)
            pj = np.einsum('jv,tvc->tjc', reg, pv, optimize=True)
            metric = scope['compute_positional_errors'](pj[valid], gj[valid], pv[valid], gv[valid]) if valid.any() else None
            pairs = {'MVE_mm': 'mve_pf', 'MPJPE_mm': 'mpjpe_pf',
                     'PA_MVE_mm': 'mve_pf_pa', 'PA_MPJPE_mm': 'mpjpe_pf_pa'}
            by_step[f'{step:02d}'] = {k: float(np.mean(metric[v]) * 1000) if metric else None for k, v in pairs.items()}
            fw = {}
            for key, native in pairs.items():
                values = [None] * len(good)
                if metric:
                    for i, v in zip(np.where(valid)[0], metric[native]):
                        values[int(i)] = float(v * 1000)
                fw[key] = values
            framewise[f'{step:02d}'] = fw
        gt = dict(vertices_world=gv, joints_world=gj, faces=faces, root_world=gj[:, 0],
                  frame_ids=as_numpy(ep.targets.frame_ids), source_frame_ids=source_ids,
                  timestamps=times, K=as_numpy(ep.targets.K),
                  T_camera_from_world=as_numpy(ep.targets.T_camera_from_world),
                  valid_frames=valid)
        domain = 'Known-camera EMDB 120-frame custom chunk; full-body SMPL mapped MVE/MPJPE; no natural-occlusion visibility labels'
        bindings = dict(labels=str(label_file), labels_sha256=sha(label_file),
                        mapping_sha256=sha(mapfile), joint_regressor_sha256=sha(regfile),
                        metric_source_sha256=sha(metric_source), valid_frames=int(valid.sum()),
                        official_end_to_end_benchmark=False)
    savez(output / 'gt.npz', **gt)
    for key, value in by_step.items():
        value['gain_vs_k00'] = {k: by_step['00'][k] - v if v is not None and by_step['00'][k] is not None else None
                               for k, v in value.copy().items()}
    result = dict(by_step=by_step, framewise=framewise, metric_domain=domain,
                  label_bindings=bindings, gt_sha256=sha(output / 'gt.npz'),
                  labels_loaded_after_all_predictions=True,
                  no_GT_selection_of_online_steps=True, frame_ids=gt['frame_ids'].tolist())
    write(output / 'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-json', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not args.device.startswith('cuda'):
        raise ValueError('DuoMo full sampling requires CUDA')
    torch.cuda.set_device(torch.device(args.device))
    case = read(args.case_json)
    os.environ['MOTIONTTT_POSE_RUN'] = case.get('run_id', RUN_ID)
    from motionttt.pose_recovery import runtime as rt
    from motionttt.ttt.inputs import load_inputs
    from motionttt.ttt.geometry import recovery_loss, InvalidObservationGeometry
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.backbones.body_export import BodyExporter
    plan, migration = demo_gate(rt)
    row, observations_path, input_binding = input_row(case, rt.OUT)
    checkpoint = Path(case.get('checkpoint', rt.OUT / 'training/similarity_historical_seed11_n1024/final.pt'))
    cp_receipt = read(checkpoint.with_name('receipt.json'))
    if not cp_receipt['complete'] or sha(checkpoint) != cp_receipt['checkpoint_sha256'] or cp_receipt['optimizer_updates'] != 1024:
        raise ValueError('Formal DuoMo checkpoint incomplete or changed')
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    cfg = copy.deepcopy(state['config'])
    if cfg['inner_steps'] != 3 or cfg['loss_mode'] != 'similarity' or cfg['training_mode'] != 'meta':
        raise ValueError('Unexpected formal DuoMo settings')
    source = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    binding = dict(case_sha256=sha(args.case_json), checkpoint_sha256=sha(checkpoint),
                   script_sha256=sha(__file__), source_commit=source,
                   source_files=rt.source_files(), source_compatibility=migration, input=input_binding, config=cfg,
                   requested_steps=list(STEPS), max_update_steps=20,
                   trajectory='One per-video W0=0 trajectory, same supports and LR for all snapshots')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / 'receipt.json'
    if receipt_path.exists():
        old = read(receipt_path)
        if old['binding'] != binding:
            raise ValueError('Existing demo binding mismatch')
        if old.get('complete'):
            for item in old['variants'].values():
                if sha(output / item['path']) != item['sha256']:
                    raise ValueError('Existing demo prediction changed')
            if (output / 'metrics.json').exists() and (output / 'gt.npz').exists():
                print('Verified existing complete demo', case['id'], flush=True)
                return
    start = time.monotonic()
    with no_labels():
        ep, cache = load_inputs(row, args.device)
        if ep.labels is not None:
            raise ValueError('Inference episode contains labels')
        observations = load_observation_bundle(observations_path)
        if not np.array_equal(as_numpy(observations.frame_ids), as_numpy(ep.targets.frame_ids)):
            raise ValueError('Observation/frame identity mismatch')
        rgb_paths = list(observations.rgb_paths)
        a = make_adapter(rt, plan)
        a.basis = state['basis'].detach().to(args.device)
        # Storage cleanup materialized the historical alias; byte identity is
        # verified and the converter uses a new isolated run-local alias.
        original_model = a.provider.upstream_root / 'data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz'
        historical_alias = ROOT / 'assets/body_models/converter_neutral/SMPLX_NEUTRAL.npz'
        if sha(original_model) != sha(historical_alias):
            raise ValueError('Historical converter body bytes differ from the released source')
        exporter = BodyExporter(a.provider.upstream_root, output / 'conversion_runtime', args.device)
        exporter.provenance['run_local_alias_reason'] = 'Historical alias is a regular file with identical SHA; preserve shared assets'
        exporter.provenance['historical_alias_sha256'] = sha(historical_alias)
        rt.strict_precision()
        frozen = [(p, p._version) for net in (a.provider.model.cs_model, a.provider.model.ws_model) for p in net.parameters()]
        if any(p.requires_grad for p, _ in frozen):
            raise ValueError('Backbone contains trainable parameters')
        weight = a.initial_weight()
        with torch.no_grad():
            base, _ = a.generate(cache['final'], weight)
        variants = {'00': dict(generate_mesh(exporter, base, ep.targets, output, 0), status='complete')}
        write(output / 'k00.json', variants['00'])
        write(output / 'input.json', dict(rgb_paths=rgb_paths, deployment_mask_path=str(Path(row['bank']).parent / 'deployment.npz')))
        trace = []
        reason = None
        for step in range(1, 21):
            if reason is None:
                try:
                    loss, details = recovery_loss(a, cache, ep, weight, cfg['loss_mode'], cfg['chunk_size'])
                    gradient = torch.autograd.grad(loss, weight)[0]
                    norm = gradient.norm()
                    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                        raise InvalidObservationGeometry('Nonfinite support loss or gradient')
                    if cfg['inner_clip'] is not None:
                        gradient = gradient * (cfg['inner_clip'] / norm.clamp_min(1e-12)).clamp(max=1.)
                    trace.append(dict(step=step, loss=float(loss.detach()), gradient_norm=float(norm.detach()),
                                      weight_norm_before=float(weight.detach().norm()), support=details))
                    weight = (weight - cfg['inner_lr'] * gradient).detach().requires_grad_(True)
                    if not torch.isfinite(weight).all():
                        raise InvalidObservationGeometry('Nonfinite fast weight')
                    del loss, gradient
                except (InvalidObservationGeometry, torch.cuda.OutOfMemoryError) as exc:
                    reason = str(exc)
                    exc.__traceback__ = None
                    gc.collect()
                    torch.cuda.empty_cache()
            if step in STEPS:
                pred = base
                if reason is None:
                    try:
                        with torch.no_grad():
                            pred, _ = a.generate(cache['final'], weight)
                        if not torch.isfinite(pred.mesh_world).all():
                            raise InvalidObservationGeometry('Nonfinite final prediction')
                        if not torch.equal(pred.root_world, base.root_world):
                            raise RuntimeError('Frozen root differs at update ' + str(step))
                    except (InvalidObservationGeometry, torch.cuda.OutOfMemoryError) as exc:
                        reason = str(exc)
                        exc.__traceback__ = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        pred = base
                key = f'{step:02d}'
                variants[key] = dict(generate_mesh(exporter, pred, ep.targets, output, step),
                                     status='fallback_to_baseline' if reason else 'complete',
                                     fallback_reason=reason, weight_norm=float(weight.detach().norm()))
                write(output / f'k{step:02d}.json', variants[key])
                write(output / 'progress.json', dict(binding=binding, variants=variants, trace=trace,
                    labels_read=False, last_step=step, complete=False))
                print('DuoMo demo', case['id'], 'step', step, variants[key]['status'], flush=True)
        if any(p._version != version for p, version in frozen):
            raise RuntimeError('Frozen backbone mutated')
        a.close()
        deployment = Path(row['bank']).parent / 'deployment.npz'
        receipt = dict(complete=True, binding=binding, labels_read=False, variants=variants,
                       trace=trace, rgb_paths=rgb_paths, observations_path=str(observations_path),
                       observations_sha256=sha(observations_path),
                       deployment_mask_path=str(deployment), deployment_mask_sha256=sha(deployment),
                       input_metadata=row.get('metadata'), converter=exporter.provenance,
                       frozen_root_exact=True, frozen_backbone_unchanged=True,
                       seconds=time.monotonic() - start,
                       peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
                       checkpoint_label='Meta-Historical seed11 final1024',
                       evaluation_pending=True)
        write(receipt_path, receipt)
    offline_metrics(case, row, ep.to('cpu'), rt.OUT, output)
    receipt['evaluation_pending'] = False
    receipt['metrics_sha256'] = sha(output / 'metrics.json')
    receipt['gt_sha256'] = sha(output / 'gt.npz')
    write(receipt_path, receipt)
    print('DuoMo demo complete', case['id'], flush=True)


if __name__ == '__main__':
    main()
