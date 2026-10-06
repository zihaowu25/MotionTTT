"""Frozen full-body conversion and offline auxiliary evaluation of sealed outputs."""
import json,sys,fcntl,os
from pathlib import Path
import numpy as np
import torch
from .common import *
from motionttt.backbones.body_export import BodyExporter
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster

def methods():
    final=json.loads((OUT/'E3/final_selection.json').read_text())
    chosen=final['promoted'] or sorted(final['candidates'],key=lambda k:(-final['candidates'][k].get('gain_mm',float('-inf')),k))[:1]
    names=['B0','M0','M0_basis20261006','M0_basis20261007','T2','O2_time_budget']
    for k in chosen:names.extend(final['candidates'][k]['methods'])
    return list(dict.fromkeys(names)),{'candidate_keys':chosen,'promoted':final['promoted'],'diagnostic_only_when_none_promoted':not bool(final['promoted']),'selection_sha256':sha256_file(OUT/'E3/final_selection.json')}

def export(rank=0,workers=8):
    p=load_plan();names,selection=methods();a=adapter();exporter=BodyExporter(a.provider.upstream_root,ROOT/'assets')
    for row in p['development'][rank::workers]:
        if retained(row):continue
        for name in names:
            raw=OUT/'predictions'/row['job']['id']/name/'motion.npz';receipt=json.loads(raw.with_name('receipt.json').read_text())
            assert receipt['complete'] and not receipt['labels_read'] and sha256_file(raw)==receipt['prediction_sha256']
            dest=OUT/'body_predictions'/row['job']['id']/(name+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.with_suffix('.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if dest.with_suffix('.json').exists():
                    r=json.loads(dest.with_suffix('.json').read_text());assert r['prediction_sha256']==receipt['prediction_sha256'] and sha256_file(dest)==r['sha256'];continue
                with np.load(raw,allow_pickle=False) as z:
                    converted={k:v.cpu().numpy() for k,v in exporter.convert(torch.as_tensor(z['mesh_world'],device='cuda')).items()}
                    np.savez_compressed(dest,**converted,root_world=z['root_world'],frame_ids=z['frame_ids'],timestamps=z['timestamps'])
                assert np.isfinite(converted['vertices_world']).all()
                write(dest.with_suffix('.json'),{'complete':True,'sha256':sha256_file(dest),'prediction_sha256':receipt['prediction_sha256'],'plan_sha256':sha256_file(OUT/'plan.json'),'labels_read':False,'converter':exporter.provenance,'selection':selection})
        print('converted',row['job']['id'],flush=True)

def evaluate():
    p=load_plan();names,selection=methods();labels=json.loads((OLD/'offline_labels.json').read_text());records=[]
    for row in p['development']:
        ident=row['job']['id'];record={'id':ident,'source_group':row['job']['source_group'],'metrics':{},'input_failure':bool(retained(row))}
        if retained(row):records.append(record);continue
        ep,_=original_inputs(row,'cpu');label=labels[row['job']['row']['candidate_id']];assert sha256_file(label['labels'])==label['labels_sha256'];lab=load_motion_labels(label['labels'],ep.targets.frame_ids)
        gtfile=Path(label['labels']).parent.parent/'full_labels'/Path(label['labels']).name
        assert sha256_file(gtfile)==json.loads(gtfile.with_suffix('.json').read_text())['sha256']
        with np.load(gtfile,allow_pickle=False) as z:
            gt=z['vertices_world'];assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
        uv,_,legal=project_world(torch.as_tensor(gt),ep.targets);frame_valid=(ep.targets.frame_valid&lab.label_valid.any(1)).numpy()
        raster=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz')).numpy()
        valid=np.broadcast_to(frame_valid[:,None],raster.shape);hidden=raster&legal.numpy()&valid;clear=(~raster)&legal.numpy()&valid
        gtroot=lab.root_world.numpy();obs=load_observation_bundle(row['job']['row']['observations']);gtj=(lab.joints_world-lab.root_world[:,None]).numpy();joint_valid=(lab.joint_valid&ep.targets.frame_valid[:,None]).numpy();dt=np.diff(ep.targets.timestamps.numpy())
        for name in names:
            dest=OUT/'body_predictions'/ident/(name+'.npz');r=json.loads(dest.with_suffix('.json').read_text());assert r['complete'] and sha256_file(dest)==r['sha256']
            with np.load(dest,allow_pickle=False) as z:
                mesh=z['vertices_world'];root=z['root_world'];assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
            error=np.linalg.norm((mesh-root[:,None])-(gt-gtroot[:,None]),axis=-1)*1000
            m={key:float(error[mask].mean()) if mask.any() else None for key,mask in [('full_hidden_pve_mm',hidden),('full_raster_clear_pve_mm',clear),('full_all_pve_mm',valid)]}
            m.update(full_world_pve_mm=float(np.linalg.norm(mesh-gt,axis=-1)[valid].mean()*1000),hidden_points=int(hidden.sum()),raster_clear_points=int(clear.sum()))
            raw=OUT/'predictions'/ident/name/'motion.npz';raw_receipt=json.loads(raw.with_name('receipt.json').read_text());assert sha256_file(raw)==raw_receipt['prediction_sha256']
            with np.load(raw,allow_pickle=False) as z:joints=np.einsum('jn,tnc->tjc',obs.joint_regressor.numpy(),z['centered_mesh'])
            joint_error=np.linalg.norm(joints-gtj,axis=-1)*1000
            velocity=np.diff(joints-gtj,axis=0)/dt[:,None,None];vvalid=joint_valid[1:]&joint_valid[:-1]
            m['lod21_centered_mpjpe_mm']=float(joint_error[joint_valid].mean()) if joint_valid.any() else None
            m['lod21_velocity_error_mm_s']=float(np.linalg.norm(velocity,axis=-1)[vvalid].mean()*1000) if vvalid.any() else None
            record['metrics'][name]=m
        record['labels_loaded_after_sealed_conversion']=True;records.append(record)
    summary={}
    for name in names:
        groups={}
        for r in records:
            if name in r['metrics']:groups.setdefault(r['source_group'],[]).append(r['metrics'][name])
        fields=['full_hidden_pve_mm','full_raster_clear_pve_mm','full_all_pve_mm','full_world_pve_mm','lod21_centered_mpjpe_mm','lod21_velocity_error_mm_s'];summary[name]={'sources':len(groups),'conditions':sum(map(len,groups.values())),'source_equal':{f:float(np.mean([np.mean([m[f] for m in g if m[f] is not None]) for g in groups.values() if any(m[f] is not None for m in g)])) for f in fields}}
    write(OUT/'evaluation/full_body_records.json',records);write(OUT/'evaluation/full_body_summary.json',{'methods':summary,'selection':selection,'surface_vertices':10475,'centering':'same frozen 595-point root, no Procrustes','clear_domain':'GT projection outside synthetic raster and in-camera; not proven naturally visible or reliable observed','all_domain':'common label-valid frames, all full-mesh vertices','official_converter_body_identity_verified':False,'joint_definition':'released 21-point 595-surface regressor; not an official benchmark MPJPE'})
    return records,summary

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['export','evaluate']);parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    export(args.rank,args.workers) if args.stage=='export' else evaluate()
