"""Independent offline evaluation of sealed sparse and full-body predictions."""
import json
from pathlib import Path
import numpy as np
import torch
from .runtime import OUT, gate, rows, write
from motionttt.runtime import sha256_file
from motionttt.ttt.inputs import load_inputs
from motionttt.data.clip_dataset import load_motion_labels, load_observation_bundle
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask, points_in_raster


def mean_error(error, mask):
    mask = np.asarray(mask)
    return float(error[mask].mean()*1000) if mask.any() else None


def evaluate(checkpoint):
    gate(); checkpoint = Path(checkpoint); records = []
    labels = json.loads((OUT / 'offline_labels.json').read_text())
    for row in rows(None, False):
        dest = OUT / 'predictions' / checkpoint.parent.name / row['job']['id']
        sealed = json.loads((dest / 'receipt.json').read_text())
        if not sealed['complete'] or sealed['labels_read'] or sealed['checkpoint_sha256'] != sha256_file(checkpoint):
            raise ValueError('Only sealed label-free predictions may be evaluated')
        record = dict(id=row['job']['id'], source_group=row['job']['source_group'], policy=row['job']['policy'], part=row['job']['part'], support_draw_seed=row['job'].get('support_draw_seed'), metrics={}, input_unavailable=sealed['input_unavailable'],
                      prediction_receipt_sha256=sha256_file(dest / 'receipt.json'))
        if sealed['input_unavailable']:
            records.append(record); continue
        ep, _ = load_inputs(row, 'cpu'); label = labels[row['job']['row']['candidate_id']]
        if label['split'] == 'train' or sha256_file(label['labels']) != label['labels_sha256']:
            raise ValueError('Invalid evaluation label split/checksum')
        lab = load_motion_labels(label['labels'], ep.targets.frame_ids)
        raster = load_mask(Path(row['bank']).parent / 'deployment.npz')
        uv, _, legal = project_world(lab.mesh_world, ep.targets)
        valid = lab.label_valid & ep.targets.frame_valid[:,None]
        hidden = points_in_raster(uv, raster) & legal & valid
        visible = ep.O & valid
        full_file = Path(label['labels']).parent.parent / 'full_labels' / Path(label['labels']).name
        if sha256_file(full_file) != json.loads(full_file.with_suffix('.json').read_text())['sha256']:
            raise ValueError('Full-body label checksum mismatch')
        with np.load(full_file, allow_pickle=False) as z:
            full_gt = z['vertices_world']
            if not np.array_equal(z['frame_ids'], ep.targets.frame_ids.numpy()): raise ValueError('Full GT frame mismatch')
        uv, _, legal = project_world(torch.as_tensor(full_gt), ep.targets)
        full_raster = points_in_raster(uv, raster)
        full_valid = (ep.targets.frame_valid & lab.label_valid.any(1))[:,None].expand_as(full_raster)
        roots = []
        for name, meta in sealed['variants'].items():
            if sha256_file(dest / (name+'.npz')) != meta['sha256'] or sha256_file(dest / (name+'_body.npz')) != meta['body_sha256']:
                raise ValueError('Prediction changed after sealing')
            with np.load(dest / (name+'.npz'), allow_pickle=False) as z:
                if not np.array_equal(z['frame_ids'], ep.targets.frame_ids.numpy()) or not np.array_equal(z['timestamps'], ep.targets.timestamps.numpy()):
                    raise ValueError('Prediction time/frame mismatch')
                mesh = z['centered_mesh']; roots.append(z['root_world'])
            gt = (lab.mesh_world-lab.root_world[:,None]).numpy(); error = np.linalg.norm(mesh-gt,axis=-1)
            metric = {k:mean_error(error,m) for k,m in [('hidden_595_pve_mm',hidden),('visible_595_pve_mm',visible),('all_595_pve_mm',valid)]}
            dt = np.diff(ep.targets.timestamps.numpy())
            vel = np.linalg.norm(np.diff(mesh-gt,axis=0)/dt[:,None,None],axis=-1)
            metric['velocity_error_mm_s'] = mean_error(vel, valid[1:] & valid[:-1])
            dt_ok = np.isfinite(dt) & (dt > 0)
            if not dt_ok.all(): raise ValueError('Invalid/duplicate timestamps')
            metadata = row['metadata']['deployment']; boundary = np.zeros(len(dt), bool)
            for edge in (metadata['first_frame']-1,metadata['stop_frame']-1):
                if 0 <= edge < len(dt): boundary[max(0,edge-1):min(len(dt),edge+2)] = True
            vv = (valid[1:] & valid[:-1]).numpy()
            metric['boundary_velocity_error_mm_s'] = mean_error(vel, vv & boundary[:,None])
            vector_vel = np.diff(mesh-gt,axis=0)/dt[:,None,None]
            acceleration = np.linalg.norm(np.diff(vector_vel,axis=0)/((dt[1:]+dt[:-1])*.5)[:,None,None],axis=-1)
            metric['acceleration_error_mm_s2'] = mean_error(acceleration, vv[1:] & vv[:-1])
            metric['root_error_mm'] = float(np.linalg.norm(roots[-1]-lab.root_world.numpy(),axis=-1).mean()*1000)
            obs = load_observation_bundle(row['job']['row']['observations'])
            jp = np.einsum('jn,tnc->tjc',obs.joint_regressor.numpy(),mesh)
            jgt = (lab.joints_world-lab.root_world[:,None]).numpy()
            jv = (lab.joint_valid & ep.targets.frame_valid[:,None]).numpy()
            metric['lod21_centered_mpjpe_mm'] = mean_error(np.linalg.norm(jp-jgt,axis=-1),jv)
            metric['lod21_velocity_error_mm_s'] = mean_error(np.linalg.norm(np.diff(jp-jgt,axis=0)/dt[:,None,None],axis=-1),jv[1:] & jv[:-1])
            with np.load(dest / (name+'_body.npz'),allow_pickle=False) as z:
                if not np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy()): raise ValueError('Body frame mismatch')
                if not np.array_equal(z['root_world'], roots[-1]): raise ValueError('Conversion root mismatch')
                full = z['vertices_world']-z['root_world'][:,None]
            error = np.linalg.norm(full-(full_gt-lab.root_world.numpy()[:,None]),axis=-1)
            metric.update({k:mean_error(error,m) for k,m in [('full_hidden_pve_mm',full_raster & legal & full_valid),
                           ('full_raster_clear_pve_mm',~full_raster & legal & full_valid),('full_all_pve_mm',full_valid)]})
            full_gt_centered = full_gt-lab.root_world.numpy()[:,None]
            fv = full_valid.numpy()
            full_vel = np.diff(full-full_gt_centered,axis=0)/dt[:,None,None]
            fvv = fv[1:] & fv[:-1]
            metric['full_velocity_error_mm_s'] = mean_error(np.linalg.norm(full_vel,axis=-1),fvv)
            metric['full_boundary_velocity_error_mm_s'] = mean_error(np.linalg.norm(full_vel,axis=-1),fvv & boundary[:,None])
            metric['full_acceleration_error_mm_s2'] = mean_error(np.linalg.norm(np.diff(full_vel,axis=0)/((dt[1:]+dt[:-1])*.5)[:,None,None],axis=-1),fvv[1:] & fvv[:-1])
            metric['hidden_points_595'] = int(hidden.sum()); metric['visible_points_595'] = int(visible.sum())
            metric['hidden_points_full'] = int((full_raster & legal & full_valid).sum())
            metric['status'] = meta['status']; record['metrics'][name] = metric
        if not all(np.array_equal(roots[0],r) for r in roots): raise ValueError('Paired frozen roots differ')
        record['labels_loaded_after_prediction_seal'] = True; records.append(record)
    write(OUT / 'evaluation' / (checkpoint.parent.name+'.json'), dict(checkpoint_sha256=sha256_file(checkpoint), records=records,
          debug_only=sealed['debug_only'], full_vertices=10475, official_benchmark=False, new_unseen_sources=False))
    print('evaluated', checkpoint.parent.name, len(records), flush=True)
