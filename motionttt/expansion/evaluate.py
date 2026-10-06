"""Offline metrics after prediction seal; no inference imports this module."""
from pathlib import Path
import json,itertools,dataclasses
import numpy as np,torch
from .common import OUT,OLD,load_plan,write,sha256_file,original_inputs,retained
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster

def metric(mesh,world,root,ep,lab,hidden,visible,deployment):
    gt=(lab.mesh_world-lab.root_world[:,None]).numpy();valid=(lab.label_valid&ep.targets.frame_valid[:,None]).numpy()
    error=np.linalg.norm(mesh-gt,axis=-1)*1000;dt=np.diff(ep.targets.timestamps.numpy());v=(np.diff(mesh,axis=0)-np.diff(gt,axis=0))/dt[:,None,None];vm=valid[1:]&valid[:-1]
    boundaries=np.zeros(len(dt),bool)
    for edge in [deployment['first_frame']-1,deployment['stop_frame']-1]:
        if 0<=edge<len(dt):boundaries[max(0,edge-1):min(len(dt),edge+2)]=True
    bm=vm&boundaries[:,None];acc=np.diff(v,axis=0)/((dt[1:]+dt[:-1])*.5)[:,None,None];am=vm[1:]&vm[:-1]
    result={k:float(error[mask].mean()) if mask.any() else None for k,mask in [('hidden_pve_mm',hidden),('visible_pve_mm',visible),('all_pve_mm',valid)]}
    result.update(velocity_error_mm_s=float(np.linalg.norm(v,axis=-1)[vm].mean()*1000) if vm.any() else None,boundary_velocity_error_mm_s=float(np.linalg.norm(v,axis=-1)[bm].mean()*1000) if bm.any() else None,acceleration_error_mm_s2=float(np.linalg.norm(acc,axis=-1)[am].mean()*1000) if am.any() else None,hidden_points=int(hidden.sum()),visible_points=int(visible.sum()),root_error_mm=float(np.linalg.norm(root-lab.root_world.numpy(),axis=-1).mean()*1000))
    return result

def evaluate(split='development',prefix=None):
    p=load_plan();rows=p['train_diagnostic'] if split=='train' else p['development'];labels=json.loads((OLD/'offline_labels.json').read_text());records=[]
    for row in rows:
        identifier=row['job']['id'];directory=OUT/'predictions'/identifier;paths=sorted(directory.glob('*/receipt.json'))
        if prefix:paths=[x for x in paths if x.parent.name.startswith(prefix)]
        if not paths:continue
        if retained(row):records.append({'id':identifier,'source_group':row['job']['source_group'],'unavailable':True,'metrics':{},'split':split});continue
        ep,_=original_inputs(row,'cpu');label=labels[row['job']['row']['candidate_id']]
        assert sha256_file(label['labels'])==label['labels_sha256'];lab=load_motion_labels(label['labels'],ep.targets.frame_ids)
        valid=lab.label_valid&ep.targets.frame_valid[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets)
        hidden=(points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&valid).numpy();visible=(ep.O&valid).numpy();metrics={}
        reference_names=['B0_train'] if split=='train' else ['B0','M0','M0_basis20261006','M0_basis20261007','T2','O2_time_budget']
        for name in reference_names:
            rpath=directory/name/'receipt.json'
            if not rpath.exists():continue
            rr=json.loads(rpath.read_text());motion=rpath.parent/'motion.npz';assert sha256_file(motion)==rr['prediction_sha256']
            with np.load(motion,allow_pickle=False) as z:m=metric(z['centered_mesh'],z['mesh_world'],z['root_world'],ep,lab,hidden,visible,row['metadata']['deployment'])
            m.update(status=rr['status'],seconds=rr.get('profiled_generation_seconds',rr['seconds']));metrics['B0' if name=='B0_train' else name]=m
        for path in paths:
            receipt=json.loads(path.read_text());assert receipt['complete'] and not receipt['labels_read']
            assert receipt['plan_sha256']==sha256_file(OUT/'plan.json')
            motion=path.parent/'motion.npz';assert sha256_file(motion)==receipt['prediction_sha256']
            with np.load(motion,allow_pickle=False) as z:
                assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy());m=metric(z['centered_mesh'],z['mesh_world'],z['root_world'],ep,lab,hidden,visible,row['metadata']['deployment'])
            m.update(status=receipt['status'],seconds=receipt.get('profiled_generation_seconds',receipt['seconds']),configuration=receipt['configuration']);metrics[path.parent.name]=m
        records.append({'id':identifier,'source_group':row['job']['source_group'],'split':split,'part':row['job']['part'],'metrics':metrics,'labels_loaded_after_prediction_seal':True})
    destination=OUT/'evaluation'/split/(prefix or 'all');write(destination/'records.json',records)
    names=sorted({name for r in records for name in r['metrics']});summary={}
    for name in names:
        groups={}
        for row in records:
            if name not in row['metrics']:continue
            groups.setdefault(row['source_group'],[]).append(row['metrics'][name])
        summary[name]={'conditions':sum(len(v) for v in groups.values()),'sources':len(groups),'fallbacks':sum(m.get('status')=='fallback' for v in groups.values() for m in v),'source_equal':{}}
        fields=['hidden_pve_mm','visible_pve_mm','all_pve_mm','boundary_velocity_error_mm_s','velocity_error_mm_s','acceleration_error_mm_s2','seconds']
        for field in fields:
            values=[np.mean([m[field] for m in ms if m.get(field) is not None]) for ms in groups.values() if any(m.get(field) is not None for m in ms)]
            summary[name]['source_equal'][field]=float(np.mean(values)) if values else None
    write(destination/'summary.json',{'split':split,'conditions':len(records),'methods':summary,'formal_sealed_test':False,'surface_points':595,'boundary_domain':'six frame edges around deployment entry/exit, common valid surface points'})
    return records,summary

def lock_rates():
    records,summary=evaluate('train','E2_');multipliers={};selection={}
    for kind in ['original','nested96','rank192','distributed','middle','ffn']:
        candidates=[]
        for multiplier in [.3,1.,3.]:
            methods=[summary.get(f'E2_{kind}_b{s}_lr{multiplier}') for s in [20261005,20261006,20261007]]
            if any(x is None or x['source_equal']['hidden_pve_mm'] is None for x in methods):continue
            hidden=np.mean([x['source_equal']['hidden_pve_mm'] for x in methods]);visible=np.mean([x['source_equal']['visible_pve_mm'] for x in methods]);base=summary['B0']['source_equal']['visible_pve_mm']
            candidates.append({'multiplier':multiplier,'hidden_pve_mm':float(hidden),'visible_increase_mm':float(visible-base)})
        feasible=[x for x in candidates if x['visible_increase_mm']<=.5]
        choice=min(feasible or candidates,key=lambda x:(x['hidden_pve_mm'],x['multiplier'])) if candidates else {'multiplier':1.}
        multipliers[kind]=choice['multiplier'];selection[kind]=candidates
    write(OUT/'calibration/locked_learning_rates.json',{'multipliers':multipliers,'train_only':True,'selection':'minimum train source-equal hidden PVE among visible increase <=0.5mm; otherwise minimum train PVE; ties lower multiplier','candidates':selection,'plan_sha256':sha256_file(OUT/'plan.json')})
