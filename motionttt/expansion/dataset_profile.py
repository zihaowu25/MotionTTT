"""Offline motion/error profile; temporal mean is not uniquely body-shape error."""
import json,numpy as np
from .common import *
from motionttt.data.clip_dataset import load_motion_labels

def summarize(names=None):
    names=names or ['B0','M0'];labels=json.loads((OLD/'offline_labels.json').read_text());parts=np.asarray(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part']);records=[]
    for row in load_plan()['development']:
        if retained(row):continue
        ep,_=original_inputs(row,'cpu');item=labels[row['job']['row']['candidate_id']];assert sha256_file(item['labels'])==item['labels_sha256'];lab=load_motion_labels(item['labels'],ep.targets.frame_ids);gtroot=lab.root_world.numpy();gt=(lab.mesh_world-lab.root_world[:,None]).numpy();dep=row['metadata']['deployment'];first,stop=dep['first_frame'],dep['stop_frame'];part=parts==dep['target_part_ids'][0];valid=(lab.label_valid&ep.targets.frame_valid[:,None]).numpy();dt=np.diff(ep.targets.timestamps.numpy());vgt=np.diff(gt,axis=0)/dt[:,None,None];domain=part[None]&valid[1:]&valid[:-1];domain[:first]=False;domain[stop-1:]=False;metrics={}
        for method in names:
            path=result_path(row,method)/'motion.npz';receipt=json.loads(path.with_name('receipt.json').read_text());assert sha256_file(path)==receipt['prediction_sha256']
            with np.load(path,allow_pickle=False) as z:root=z['root_world'];mesh=z['centered_mesh']
            root_valid=(ep.targets.frame_valid&lab.label_valid.any(1)).numpy();idx=np.flatnonzero(root_valid);initial=int(idx[0]) if idx.size else 0;root_delta=(root-root[initial])-(gtroot-gtroot[initial]);error=mesh[first:stop,part]-gt[first:stop,part];mask=valid[first:stop,part];mean=np.sum(np.where(mask[...,None],error,0),axis=0)/np.maximum(mask.sum(0)[:,None],1);static=np.broadcast_to(mean,error.shape);dynamic=error-static
            rms=lambda x:float(np.sqrt((x[mask]**2).mean())*1000) if mask.any() else None
            metrics[method]={'root_absolute_error_mm':float(np.linalg.norm(root-gtroot,axis=-1)[root_valid].mean()*1000) if idx.size else None,'root_first_valid_aligned_displacement_error_mm':float(np.linalg.norm(root_delta,axis=-1)[root_valid].mean()*1000) if idx.size else None,'part_error_coordinate_rms_mm':rms(error),'part_time_mean_offset_rms_mm':rms(static),'part_time_varying_error_rms_mm':rms(dynamic)}
        records.append({'id':row['job']['id'],'source_group':row['job']['source_group'],'part':row['job']['part'],'GT_part_speed_mean_mm_s':float(np.linalg.norm(vgt,axis=-1)[domain].mean()*1000) if domain.any() else None,'metrics':metrics})
    summary={}
    for method in names:
        groups={}
        for row in records:groups.setdefault(row['source_group'],[]).append(row['metrics'][method])
        summary[method]={}
        for key in next(iter(groups.values()))[0]:
            means=[np.mean([m[key] for m in group if m[key] is not None]) for group in groups.values() if any(m[key] is not None for m in group)];summary[method][key]=float(np.mean(means)) if means else None
    write(OUT/'analysis/frozen_root_and_temporal_profile.json',{'records':records,'source_equal':summary,'labels_read_offline_only':True,'primary_metric_changed':False,'domain':'known target anatomical part during synthetic gap; not exact raster-hidden domain','temporal_decomposition':'Coordinate error RMS orthogonally decomposed into per-point temporal mean and deviations; mean offset is not uniquely shape error','root_displacement_alignment':'subtract each trajectory first common-valid position; does not align rotation or scale','camera_source':'benchmark_known_camera','module_sha256':sha256_file(Path(__file__))});return summary
