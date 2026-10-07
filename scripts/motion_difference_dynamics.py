"""After-seal decomposition of constant offset and centered time variation."""
import json,collections
from pathlib import Path
import numpy as np,torch
from motionttt.motion_evidence.runtime import OUT,plan
from motionttt.expansion.common import OLD,write,sha256_file,retained
from motionttt.expansion import common as legacy
from motionttt.data.clip_dataset import load_motion_labels

def summarize():
    p=plan();labels=json.loads((OLD/'offline_labels.json').read_text());rates=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers'];names=['B0','M0','O2_time_budget']+[f'{mode}_{policy}_b20261005_m{rates[mode]}_capsule' for mode,policy in [('uv','sgd'),('uv_pairs','sgd'),('delta','sgd'),('delta','clip')]];records=[]
    for row in p['development']:
        if retained(row):continue
        ep,_=legacy.original_inputs(row,'cpu');label=labels[row['job']['row']['candidate_id']];assert sha256_file(label['labels'])==label['labels_sha256'];lab=load_motion_labels(label['labels'],ep.targets.frame_ids);gt=(lab.mesh_world-lab.root_world[:,None]).numpy();valid=(lab.label_valid&ep.targets.frame_valid[:,None]).numpy();metric={}
        for name in names:
            path=(legacy.result_path(row,name) if name in ('B0','M0','O2_time_budget') else OUT/'predictions'/row['job']['id']/name)/'motion.npz';receipt=json.loads(path.with_name('receipt.json').read_text());assert sha256_file(path)==receipt['prediction_sha256']
            with np.load(path,allow_pickle=False) as z:residual=z['centered_mesh']-gt
            count=valid.sum(0);offset=(residual*valid[...,None]).sum(0)/np.maximum(count[:,None],1);dynamic=residual-offset[None];pairs=valid[5:]&valid[:-5];lag=ep.targets.frame_ids.numpy()[5:]-ep.targets.frame_ids.numpy()[:-5];pairs&=lag[:,None]==5
            metric[name]={'mean_offset_mm':float(np.linalg.norm(offset,axis=-1)[count>0].mean()*1000),'dynamic_residual_mm':float(np.linalg.norm(dynamic,axis=-1)[valid].mean()*1000),'lag5_difference_error_mm':float(np.linalg.norm(residual[5:]-residual[:-5],axis=-1)[pairs].mean()*1000)}
        records.append({'id':row['job']['id'],'source_group':row['job']['source_group'],'metrics':metric})
    summary={}
    for name in names:
        summary[name]={}
        for field in ('mean_offset_mm','dynamic_residual_mm','lag5_difference_error_mm'):
            groups=collections.defaultdict(list)
            for row in records:groups[row['source_group']].append(row['metrics'][name][field])
            summary[name][field]=float(np.mean([np.mean(v) for v in groups.values()]))
    write(OUT/'evaluation/dynamic_decomposition.json',{'methods':summary,'records':records,'source_equal':True,'scope':'whole clip common valid 595 points; constant per-point temporal bias separated from residual variation; not hidden-only metric','GT_only_offline':True,'source_sha256':sha256_file(Path(__file__))})
