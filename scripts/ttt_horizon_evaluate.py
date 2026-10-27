"""Separate post-seal GT evaluator for one immutable long-horizon prediction.

Never imports an online adapter, loads a fast weight, or changes an update state.
"""
import argparse
import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import numpy as np
import torch
from ttt_horizon_panel import read, write, sha, projection


def load_bound(record):
    if sha(record['path']) != record['sha256']:
        raise ValueError('Sealed label/input checksum mismatch: ' + record['path'])
    with np.load(record['path'], allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def summarize(error, masks):
    metrics, framewise = {}, {}
    for name, mask in masks.items():
        mask = np.asarray(mask, bool)
        metrics[name] = float(error[mask].mean()) if mask.any() else None
        framewise[name] = [float(e[m].mean()) if m.any() else None for e, m in zip(error, mask)]
    return metrics, framewise


def temporal(pred, target, times, good, owned=None):
    owned = np.ones(len(good), bool) if owned is None else owned
    dt = np.diff(times)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError('Non-increasing evaluation timestamps')
    velocity_error = np.diff(pred-target, axis=0)/dt[:, None, None]
    acceleration_error = np.diff(velocity_error, axis=0)/((dt[1:]+dt[:-1])/2)[:, None, None]
    pred_velocity = np.diff(pred, axis=0)/dt[:, None, None]
    pred_acceleration = np.diff(pred_velocity, axis=0)/((dt[1:]+dt[:-1])/2)[:, None, None]
    jerk = np.diff(pred_acceleration, axis=0)/((times[3:]-times[:-3])/3)[:, None, None]
    vm = good[:-1] & good[1:] & owned[1:]
    am = good[:-2] & good[1:-1] & good[2:] & owned[1:-1]
    jm = good[:-3] & good[1:-2] & good[2:-1] & good[3:] & owned[2:-1]
    entries = [('VelocityError_mm_s', np.linalg.norm(velocity_error, axis=-1).mean(1)*1000, vm, 1),
               ('AccelError_mm_s2', np.linalg.norm(acceleration_error, axis=-1).mean(1)*1000, am, 1),
               ('Jerk_m_s3', np.linalg.norm(jerk, axis=-1).mean(1), jm, 2)]
    metrics, framewise = {}, {}
    for key, values, mask, offset in entries:
        metrics[key] = float(values[mask].mean()) if mask.any() else None
        frames = [None]*len(good)
        for i in np.where(mask)[0]:
            frames[int(i+offset)] = float(values[i])
        framewise[key] = frames
    return metrics, framewise


def sparse_geometry(vertices, device):
    import joblib
    folder = ROOT / 'assets/topology/external/reconstruction'
    matrix = joblib.load(folder / 'smplx_to_lod6.pkl').float().to(device)
    reg = torch.load(folder / 'lod6_to_joints.pt', map_location=device, weights_only=False).to_dense().float()
    v = torch.as_tensor(vertices, device=device)
    mapped = (matrix @ v.permute(1, 0, 2).reshape(10475, -1)).reshape(595, len(v), 3).permute(1, 0, 2)
    root = torch.einsum('v,tvc->tc', reg[12], mapped)
    return mapped.cpu().numpy(), root.cpu().numpy()


def bedlam(case, pred, backbone, device):
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.observations.raster_occlusion import load_mask, points_in_raster
    labels = case['bindings']['labels']
    full, sparse = load_bound(labels['full']), load_bound(labels['sparse'])
    if not np.array_equal(full['frame_ids'], pred['frame_ids']) or not np.array_equal(sparse['frame_ids'], pred['frame_ids']):
        raise ValueError('BEDLAM prediction/GT frame mismatch')
    obs = load_observation_bundle(case['bindings']['observations']['path'])
    raster = load_mask(case['bindings']['deployment_mask']['path'])
    uv, legal = projection(full['vertices_world'], obs.K.numpy(), obs.T_camera_from_world.numpy())
    hit = points_in_raster(torch.from_numpy(uv), raster).numpy()
    label_valid = sparse['label_valid'].astype(bool)
    valid_frame = label_valid.any(1)
    full_valid = np.broadcast_to(valid_frame[:, None], full['vertices_world'].shape[:2]).copy()
    ps, geometry_root = sparse_geometry(pred['vertices_world'], device)
    if backbone == 'duomo':
        ps = pred.get('sparse_world', ps)
        valid_frame &= obs.frame_valid.numpy()
        full_valid &= valid_frame[:, None]
        pred_root = pred['root_world']
        masks = {'PVE_H_Full_mm': hit & legal & full_valid,
                 'PVE_Clear_Full_mm': ~hit & legal & full_valid,
                 'PVE_All_Full_mm': full_valid}
        mask_definition = 'DuoMo demo: H=deployment-hit & legal-depth>1e-5; Clear=nonhit & legal; All=valid frames'
    else:
        camera = np.einsum('tij,tnj->tni', obs.T_camera_from_world.numpy()[:, :3, :3], full['vertices_world']) + obs.T_camera_from_world.numpy()[:, None, :3, 3]
        hidden = hit & (camera[..., 2] > .01)
        pred_root = geometry_root
        masks = {'PVE_H_Full_mm': hidden & full_valid,
                 'PVE_Clear_Full_mm': ~hidden & full_valid,
                 'PVE_All_Full_mm': full_valid}
        mask_definition = 'GENMO demo: H=deployment-hit & depth>.01; Clear=~H; All=label-valid frames'
    error = np.linalg.norm((pred['vertices_world']-pred_root[:, None]) -
                           (full['vertices_world']-sparse['root_world'][:, None]), axis=-1)*1000
    metrics, frames = summarize(error, masks)
    suv, slegal = projection(sparse['mesh_world'], obs.K.numpy(), obs.T_camera_from_world.numpy())
    sh = points_in_raster(torch.from_numpy(suv), raster).numpy() & slegal
    se = np.linalg.norm((ps-pred_root[:, None])-(sparse['mesh_world']-sparse['root_world'][:, None]), axis=-1)*1000
    sm, sf = summarize(se, {'PVE_H_595_mm': sh & label_valid,
                            'PVE_Clear_595_mm': ~sh & label_valid,
                            'PVE_All_595_mm': label_valid})
    metrics.update(sm); frames.update(sf)
    tm, tf = temporal(ps-pred_root[:, None], sparse['mesh_world']-sparse['root_world'][:, None],
                      np.asarray(pred['timestamps'], float), valid_frame)
    metrics.update(tm); frames.update(tf)
    return metrics, frames, dict(metric_domain='BEDLAM controlled RGB mask; root-centered SMPL-X10475 and595; observed development',
        mask_definition=mask_definition, temporal_domain='Root-centered 595-point surface; consecutive valid timestamps',
        valid_frames=int(valid_frame.sum()), mask_counts={k:int(v.sum()) for k,v in masks.items()},
        label_sha256={k:v['sha256'] for k,v in labels.items()}, NA_reasons={})


def emdb(case, pred, device):
    import joblib
    labels = load_bound(case['bindings']['labels']['full'])
    expected = labels['source_frame_ids']
    if not (np.array_equal(pred['frame_ids'], expected) or np.array_equal(pred['frame_ids'], np.arange(len(expected)))):
        raise ValueError('EMDB prediction time identities differ')
    times = labels['timestamps']
    if not np.allclose(pred['timestamps']-pred['timestamps'][0], times-times[0], atol=1e-8, rtol=0):
        raise ValueError('EMDB prediction timestamp spacing differs')
    mapfile = ROOT / 'assets/body_models/conversion/smplx2smpl.pkl'
    regfile = ROOT.parent / 'open-source/GEM/gem/utils/body_model/smpl_neutral_J_regressor.pt'
    mapping = torch.as_tensor(np.asarray(joblib.load(mapfile)['matrix'], np.float32).squeeze(), device=device)
    vertices = torch.as_tensor(pred['vertices_world'], device=device)
    pv = (mapping @ vertices.permute(1,0,2).reshape(10475,-1)).reshape(6890,len(vertices),3).permute(1,0,2).cpu().numpy()
    reg = torch.load(regfile, map_location='cpu', weights_only=True).numpy()
    pj = np.einsum('jv,tvc->tjc', reg, pv, optimize=True)
    metric_source = ROOT / 'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/remaining_tables_20261010/helpers/emdb_official/evaluation_metrics.py'
    tree = ast.parse(metric_source.read_text())
    scope = {'np': np}
    needed = {'align_by_pelvis', 'compute_similarity_transform', 'compute_positional_errors'}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in needed], type_ignores=[]), str(metric_source), 'exec'), scope)
    good = labels['good_frames_mask'].astype(bool)
    owned = np.zeros(len(good), bool); owned[labels['local_score_frames']] = True
    valid = good & owned
    metric = scope['compute_positional_errors'](pj[valid], labels['joints_world'][valid], pv[valid], labels['vertices_world'][valid]) if valid.any() else None
    pairs = {'MVE_mm':'mve_pf', 'MPJPE_mm':'mpjpe_pf', 'PA_MVE_mm':'mve_pf_pa', 'PA_MPJPE_mm':'mpjpe_pf_pa'}
    metrics, frames = {}, {}
    for name, key in pairs.items():
        metrics[name] = float(metric[key].mean()*1000) if metric is not None else None
        fw = [None]*len(valid)
        if metric is not None:
            for index, value in zip(np.where(valid)[0], metric[key]):
                fw[int(index)] = float(value*1000)
        frames[name] = fw
    tm, tf = temporal(pj, labels['joints_world'], times, good, owned)
    metrics.update(tm); frames.update(tf)
    metrics.update(PVE_H_Full_mm=None, PVE_Clear_Full_mm=None)
    return metrics, frames, dict(metric_domain='EMDB known-camera120-frame custom chunks; mapped SMPL whole-body official positional metric functions; no natural visibility GT',
        temporal_domain='Native SMPL24 joints, consecutive valid timestamps; acceleration of error and prediction jerk',
        valid_frames=int(valid.sum()), labels_sha256=case['bindings']['labels']['full']['sha256'],
        mapping_sha256=sha(mapfile), regressor_sha256=sha(regfile), metric_source_sha256=sha(metric_source),
        official_end_to_end_benchmark=False,
        NA_reasons={'PVE_H_Full_mm':'Natural occlusion-region GT is unavailable', 'PVE_Clear_Full_mm':'Natural visibility-region GT is unavailable'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-json', type=Path, required=True)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--backbone', choices=['duomo','genmo'], required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    case = read(args.case_json)
    path = args.folder / f'k{args.step:02d}.npz'
    receipt_path = path.with_suffix('.json')
    receipt = read(receipt_path)
    expected = receipt.get('prediction_sha256', receipt.get('sha256'))
    if not expected or sha(path) != expected or receipt.get('complete') is False:
        raise ValueError('Prediction missing a valid immutable seal')
    if receipt.get('labels_read_online', receipt.get('online_labels_read', False)):
        raise ValueError('Online prediction read labels')
    with np.load(path, allow_pickle=False) as z:
        pred = {k:z[k].copy() for k in ['vertices_world','root_world','frame_ids','timestamps']}
        if 'sparse_world' in z:
            pred['sparse_world'] = z['sparse_world'].copy()
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ValueError('Nonfinite prediction; evaluator must not silently replace it')
    with torch.no_grad():
        metrics, framewise, metadata = (bedlam(case,pred,args.backbone,args.device) if case['dataset']=='bedlam' else emdb(case,pred,args.device))
    write(args.output, dict(schema_version='ttt_horizon_metrics_v1', case=case['name'], id=case['id'],
          backbone=args.backbone, step=args.step, dataset=case['dataset'], source_group=case['source_group'],
          subject=case['subject'], part=case['part'], status='ready',
          prediction_status=receipt.get('status', 'ready'), fallback_reason=receipt.get('fallback_reason'),
          metrics=metrics, framewise=framewise,
          prediction_sha256=expected, prediction_receipt_sha256=sha(receipt_path), case_sha256=sha(args.case_json),
          evaluator_sha256=sha(__file__), labels_read_only_in_this_post_seal_process=True,
          fast_weights_read=False, **metadata))
    print(json.dumps(dict(case=case['name'], step=args.step, metrics=metrics)))


if __name__ == '__main__':
    main()
