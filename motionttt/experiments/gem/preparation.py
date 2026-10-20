"""Prepare independent GEM evidence, preserving the deployed RGB occlusion."""
from pathlib import Path
import fcntl
import json
import time
import cv2
import numpy as np
import torch
from .runtime import ROOT,OUT,OLD,config,write,sha,digest,rows,precision,source_binding
from motionttt.paths import rebase_dataset_references
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import load_episode_bank
from motionttt.observations.raster_occlusion import load_mask,save_mask
from motionttt.backbones.gem.conditioning import GEMFrontend,joint_hits,support_raster,PARTS
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import AdaptationFailure


def preparation_binding():
    files=['motionttt/backbones/gem/adapter.py','motionttt/backbones/gem/conditioning.py',
           'motionttt/experiments/gem/preparation.py','configs/backbones/gem.json',
           'motionttt/ttt/fast_weights.py','motionttt/backbones/base.py']
    return {p:sha(ROOT/p) for p in files}


def plan():
    if (OUT/'plan.json').exists():
        raise FileExistsError('GEM plan already exists')
    original=json.loads((OLD/'episode_index.json').read_text())
    selected=[x for x in original if x['job']['split']!='train' or x['job']['policy']=='historical']
    jobs=[]
    for x in sorted(selected,key=lambda r:digest(r['job']['id'])):
        x=rebase_dataset_references(x)
        jobs.append({'job':x['job'],'old_bank':x.get('bank'),
                     'deployment_raster':str(Path(x['bank']).parent/'deployment.npz') if x.get('bank') else None,
                     'old_status':x['status']})
    cfg=config()
    upstream=subprocess_commit(cfg['upstream_root'])
    if upstream!=cfg['upstream_commit']:
        raise ValueError('Unexpected upstream revision')
    labels=rebase_dataset_references(json.loads((OLD/'offline_labels.json').read_text()))
    write(OUT/'offline_labels.json',labels)
    write(OUT/'plan.json',dict(version='gem_ttt_v1',date='2026-10-21',jobs=jobs,backbone=cfg,
        old_index_sha256=sha(OLD/'episode_index.json'),development_only=True,contains_labels=False,
        supports=2,inner_steps=3,train_seeds=[11,29,47],meta_updates=1024,
        observation_type='GEM native COCO17; confidence and raster exclusion, not GT visibility',
        root_policy=cfg['root_policy'],postprocessing=False,outer_topology='existing 595 point barycentric surface map of SMPL-X',
        full_mesh_topology='SMPL-X, actual 10475 vertex output verified before release',
        camera_protocol='known-camera lifting of GEM camera-space prediction',
        numeric_promotion_gate=False,source_files_at_planning=source_binding()))
    print('planned',len(jobs),'train',sum(x['job']['split']=='train' for x in jobs),flush=True)


def subprocess_commit(path):
    import subprocess
    return subprocess.check_output(['git','-c',f'safe.directory={path}','-C',path,'rev-parse','HEAD'],text=True).strip()


def select_part(reliable, timestamps):
    fps=1/float(np.median(np.diff(timestamps)))
    candidates=[]
    for name,ids in PARTS.items():
        missing=~reliable[:,ids].all(1)
        padded=np.r_[False,missing,False];edges=np.flatnonzero(padded[1:]!=padded[:-1])
        run=max((b-a for a,b in zip(edges[::2],edges[1::2])),default=0)
        candidates.append((run,missing.mean(),name))
    run,_,name=max(candidates)
    return name,float(np.clip(run/fps,.25,2.)),fps


def make_data(evidence,obs,raster):
    import sys
    sys.path.insert(0,str(Path(config()['upstream_root'])/'scripts/demo'))
    from demo_smpl_hpe import assemble_data
    from gem.utils.geo_transform import compute_cam_angvel
    kp=evidence['kp2d'].clone()
    reliable=(kp[...,2].numpy()>.55)&~joint_hits(kp[...,:2].numpy(),raster)
    kp[...,2][~torch.from_numpy(reliable)]=0
    R=obs.T_camera_from_world[:,:3,:3].cpu()
    velocity=compute_cam_angvel(R,padding_last=True)
    data=assemble_data(kp,evidence['bbx_xys'],obs.K.cpu(),velocity,torch.zeros(len(kp),3),R,
                       evidence['f_imgseq'],torch.ones(len(kp),dtype=torch.bool),False)
    return data,reliable


def worker(rank=0,workers=8,limit=None,only_ids=None):
    precision();cfg=config();adapter=GEMAdapter(cfg);frontend=GEMFrontend(cfg['upstream_root'],ROOT/'assets')
    items=rows()
    if only_ids is not None:items=[r for r in items if r['job']['id'] in only_ids]
    if limit is not None:items=items[:limit]
    for record in items[rank::workers]:
        job=record['job'];folder=OUT/'inputs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
        with (folder/'lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            receipt=folder/'receipt.json'
            if receipt.exists():
                if json.loads(receipt.read_text()).get('preparation_binding')!=preparation_binding():
                    raise ValueError('Cached preparation source differs; migrate explicitly')
                continue
            begin=time.monotonic()
            try:
                obs_path=Path(job['row']['observations'])
                obs=load_observation_bundle(obs_path)
                if not record.get('deployment_raster') or not Path(record['deployment_raster']).exists():
                    raise AdaptationFailure('Historical deployment mask unavailable; condition retained')
                D=load_mask(record['deployment_raster'])
                raw=np.stack([cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB) for p in obs.rgb_paths])
                deployed=raw.copy();deployed[D]=0
                ep_old,_=load_episode_bank(record['old_bank'],'cpu')
                reference=ep_old.targets.uv.numpy();reference_allowed=ep_old.O.numpy()
                evidence=frontend.extract(deployed,reference,reference_allowed)
                data,O=make_data(evidence,obs,D)
                calibration={'K':obs.K.cpu(),'T_camera_from_world':obs.T_camera_from_world.cpu()}
                seed=int(job['seed']%(2**31))
                final=adapter.prepare_role(data,calibration,seed+3000)
                part,duration,fps=select_part(O,obs.timestamps.numpy())
                supports=[];support_info=[];fallback=None
                for i in range(2):
                    try:
                        S,M,info=support_raster(evidence['kp2d'].numpy(),O,
                            {'bbx_xys':evidence['bbx_xys'],'image_shape':raw.shape[1:3]},duration,fps,seed+1000+i*997,part)
                        combined=D|S;rgb=raw.copy();rgb[combined]=0
                        anchors_hint=O&~joint_hits(evidence['kp2d'][...,:2].numpy(),S)
                        fresh=frontend.extract(rgb,evidence['kp2d'][...,:2].numpy(),anchors_hint)
                        fresh_data,fresh_visible=make_data(fresh,obs,combined)
                        anchors=O&fresh_visible&~joint_hits(evidence['kp2d'][...,:2].numpy(),S)
                        if (M.any(1)&~anchors.any(1)).any():
                            raise AdaptationFailure('Fresh support lost all anchors in a target frame')
                        role=adapter.prepare_role(fresh_data,calibration,seed+1000+i)
                        save_mask(folder/f'support_{i}.npz',S)
                        supports.append(dict(role=role,target_mask=torch.from_numpy(M),anchors=torch.from_numpy(anchors)))
                        support_info.append(dict(**info,pixel_sha256=fresh['pixel_sha256'],
                                                 mask_sha256=sha(folder/f'support_{i}.npz')))
                    except AdaptationFailure as exc:
                        fallback=str(exc);supports=[];break
                episode=dict(contains_labels=False,final=final,supports=supports,
                    target_uv=evidence['kp2d'][...,:2],target_confidence=evidence['kp2d'][...,2],
                    reliable_visible=torch.from_numpy(O),image_size=obs.image_size.cpu(),
                    frame_ids=obs.frame_ids.cpu(),timestamps=obs.timestamps.cpu(),fallback_reason=fallback)
                path=folder/'episode.pt';tmp=folder/'episode.partial';torch.save(episode,tmp);tmp.replace(path)
                write(receipt,dict(id=job['id'],status='fallback' if fallback else 'ready',episode=str(path),
                    episode_sha256=sha(path),job=job,contains_labels=False,labels_read=False,
                    observation_sha256=sha(obs_path),deployment_raster=record['deployment_raster'],
                    deployment_mask_sha256=sha(record['deployment_raster']),pixel_sha256=evidence['pixel_sha256'],
                    observation_type='native COCO17',target_association='permitted masked-input 2D evidence only',
                    support=support_info,fallback_reason=fallback,seconds=time.monotonic()-begin,
                    preparation_binding=preparation_binding()))
            except (AdaptationFailure,FileNotFoundError) as exc:
                write(receipt,dict(id=job['id'],job=job,status='input_failure',reason=str(exc),labels_read=False,
                                   seconds=time.monotonic()-begin,preparation_binding=preparation_binding()))
            print('prepared',job['id'],json.loads(receipt.read_text())['status'],flush=True)
    adapter.close()
