"""Independent, label-free EMDB transfer runner for the sealed GEM experiment.

This module does not import any 3D annotation reader. Known-camera chunks and
full sequences share RGB, association hints, and frozen final-step parameters.
"""
import argparse,json,time,gc
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from .runtime import ROOT,OUT,OLD,DATA,config,sha,write,digest,precision,verify_seal
from .inference import forbid_labels,basis_checkpoint
from .preparation import make_data,select_part
from motionttt.paths import rebase_dataset_references
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.backbones.gem.conditioning import GEMFrontend,support_raster,joint_hits
from motionttt.observations.raster_occlusion import save_mask
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure,restrict_recovery_observations

EXTERNAL=OUT/'external_emdb'


def read(path):return rebase_dataset_references(json.loads(Path(path).read_text()))


def binding():
    return dict(module_sha256=sha(__file__),backbone=config(),
                companion_sha256={n:sha(Path(__file__).with_name(n)) for n in ['external_evaluation.py','external_visual.py']},
                supervision_view_sha256=sha(ROOT/'motionttt/ttt/episodic.py'),
                recovery_objective_sha256=sha(ROOT/'motionttt/ttt/objectives.py'),
                bedlam_seal_sha256=sha(OUT/'protocol/seal.json') if (OUT/'protocol/seal.json').exists() else None)


def make_plan(debug=False):
    if debug:
        if not EXTERNAL.is_relative_to(OUT/'debug'):raise ValueError('Debug plan must use a separate debug directory')
    else:
        verify_seal()
        check=read(OUT/'debug/external_smoke_acceptance_v3.json')
        if not check['passed'] or any(check['binding'][k]!=binding()[k] for k in ['module_sha256','companion_sha256','backbone',
                    'supervision_view_sha256','recovery_objective_sha256']):
            raise ValueError('External actual inference/evaluation smoke is missing or stale')
    protocol=DATA/'EMDB/metadata/evaluation_protocol_v1.json';original=read(protocol)
    jobs=[];groups={}
    for chunk in original['chunks']:
        ident=chunk['id'];manifest=DATA/'EMDB/prepared/evaluation_v1'/ident/'input_manifest.json'
        groups.setdefault(chunk['sequence'],[]).append(chunk)
        jobs.append(dict(id=ident,track='known_chunks',sequence=chunk['sequence'],
            chunks=[chunk],manifest=str(manifest),manifest_sha256=sha(manifest)))
    for sequence,chunks in sorted(groups.items()):
        manifest=DATA/'EMDB/prepared/fullsequence_external_v1'/sequence/'input_manifest.json'
        if not manifest.exists():raise FileNotFoundError(manifest)
        jobs.append(dict(id=sequence,track='known_full',sequence=sequence,
            chunks=sorted(chunks,key=lambda c:c['source_frames'][0]),manifest=str(manifest),manifest_sha256=sha(manifest)))
    plan=dict(version='gem_ttt_v1_external_emdb',jobs=jobs,protocol_sha256=sha(protocol),
        model_selection='Reuse locked BEDLAM training-only hyperparameters and final Meta seeds; no EMDB selection',
        methods=['g0','fixed','meta11','meta29','meta47'],steps=3,supports=2,
        known_camera=True,full_sequence_resets='once per complete video',
        natural_occlusion_visibility_available=False,world_trajectory_claim=False,
        association='Previously permitted label-free COCO17 tracks for association only; fresh GEM conditions and targets',
        observed_before=True,pretrained_overlap_verified=False,binding=binding())
    path=EXTERNAL/'plan.json'
    if path.exists() and read(path)!=plan:raise ValueError('External plan changed; explicit migration required')
    write(path,plan)


def jobs(track=None):
    plan=read(EXTERNAL/'plan.json')
    if plan['binding']!=binding():raise ValueError('External source/config/seal changed')
    return [x for x in plan['jobs'] if track is None or x['track']==track]


def input_arrays(job):
    if sha(job['manifest'])!=job['manifest_sha256']:raise ValueError('External input manifest changed')
    ids=sorted({f for c in job['chunks'] for f in c['source_frames']})
    length=len(ids);lookup={v:i for i,v in enumerate(ids)}
    K=np.zeros((length,3,3),np.float64);T=np.zeros((length,4,4),np.float64)
    image_size=np.zeros((length,2),np.int64);times=np.zeros(length,np.float64)
    hints=np.zeros((length,17,2),np.float32);allowed=np.zeros((length,17),bool)
    filled=np.zeros(length,bool);evidence=[]
    shared=OLD/'remaining_tables_20261010/gvhmr_emdb_v1'
    for chunk in job['chunks']:
        manifest=DATA/'EMDB/prepared/evaluation_v1'/chunk['id']/'input_manifest.json';m=read(manifest)
        if sha(m['camera'])!=m['camera_sha256']:raise ValueError('External camera changed')
        loc=np.array(chunk['local_score_frames']) if job['track']=='known_full' else np.arange(chunk['length'])
        dst=np.array([lookup[chunk['source_frames'][i]] for i in loc])
        with np.load(m['camera'],allow_pickle=False) as z:
            K[dst]=z['K'][loc];T[dst]=z['T_camera_from_world'][loc]
            image_size[dst]=z['image_size'][loc];times[dst]=z['timestamps'][loc]
            if job['track']=='known_full':
                dt=float(np.median(np.diff(z['timestamps'])))
                times[dst]+=chunk['source_frames'][0]*dt
        track=shared/chunk['id']/'GVHMR/vitpose.pt'
        if track.exists():
            kp=torch.load(track,map_location='cpu',weights_only=True).numpy()
            if kp.shape!=(chunk['length'],17,3):raise ValueError('Association track shape differs')
            hints[dst]=kp[loc,:,:2];allowed[dst]=kp[loc,:,2]>.55
            evidence.append(dict(path=str(track),sha256=sha(track)))
        if filled[dst].any():raise ValueError('Full-sequence frame ownership overlaps')
        filled[dst]=True
    if not filled.all():raise ValueError('External camera/ownership coverage incomplete')
    T=T@np.linalg.inv(T[0]);T[0]=np.eye(4)
    if length>1 and not (np.diff(times)>0).all():raise ValueError('External timestamps are not strictly increasing')
    directory=Path(job['chunks'][0]['source_rgb_directory']);all_rgb=sorted(directory.glob('*.jpg'))
    paths=[all_rgb[i] for i in ids]
    if len(paths)!=length:raise ValueError('External RGB frames incomplete')
    obs=SimpleNamespace(K=torch.from_numpy(K).float(),T_camera_from_world=torch.from_numpy(T).float(),
        image_size=torch.from_numpy(image_size),timestamps=torch.from_numpy(times),frame_ids=torch.tensor(ids))
    return obs,paths,hints,allowed,evidence


def prepare(rank=0,workers=1,track=None,limit=None):
    precision();a=GEMAdapter(config());frontend=GEMFrontend(config()['upstream_root'],ROOT/'assets')
    selected=jobs(track)
    if limit is not None:selected=selected[:limit]
    with forbid_labels():
        for job in selected[rank::workers]:
            folder=EXTERNAL/'inputs'/job['track']/job['id'];receipt=folder/'receipt.json'
            if receipt.exists():
                if read(receipt)['binding']!=binding():raise ValueError('External preparation binding differs')
                continue
            start=time.monotonic();folder.mkdir(parents=True,exist_ok=True)
            common=dict(id=job['id'],track=job['track'],sequence=job['sequence'],binding=binding(),
                plan_sha256=sha(EXTERNAL/'plan.json'),labels_read=False)
            try:
                obs,paths,reference,allowed,evidence=input_arrays(job)
                if not allowed.any():raise AdaptationFailure('No permitted target association evidence')
                rgb=np.stack([cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB) for p in paths])
                empty=np.zeros(rgb.shape[:3],bool)
                original=frontend.extract(rgb,reference,allowed);data,O=make_data(original,obs,empty)
                cal=dict(K=obs.K,T_camera_from_world=obs.T_camera_from_world)
                seed=int(digest(job['id'])[:8],16)%(2**31-4000)
                final=a.prepare_role(data,cal,seed+3000);supports=[];support_info=[];fallback=None
                part,duration,fps=select_part(O,obs.timestamps.numpy())
                for i in range(2):
                    try:
                        S,M,info=support_raster(original['kp2d'].numpy(),O,
                            dict(bbx_xys=original['bbx_xys'],image_shape=rgb.shape[1:3]),duration,fps,seed+1000+i*997,part)
                        masked=rgb.copy();masked[S]=0
                        fresh=frontend.extract(masked,original['kp2d'][...,:2].numpy(),O&~joint_hits(original['kp2d'][...,:2].numpy(),S))
                        data_i,visible=make_data(fresh,obs,S)
                        anchors=O&visible&~joint_hits(original['kp2d'][...,:2].numpy(),S)
                        if (M.any(1)&~anchors.any(1)).any():raise AdaptationFailure('No fresh support anchors')
                        role=a.prepare_role(data_i,cal,seed+1000+i)
                        save_mask(folder/f'support_{i}.npz',S)
                        supports.append(dict(role=role,target_mask=torch.from_numpy(M),anchors=torch.from_numpy(anchors)))
                        support_info.append(dict(**info,pixel_sha256=fresh['pixel_sha256'],mask_sha256=sha(folder/f'support_{i}.npz')))
                    except AdaptationFailure as exc:supports=[];fallback=str(exc);break
                ep=dict(contains_labels=False,final=final,supports=supports,target_uv=original['kp2d'][...,:2],
                    target_confidence=original['kp2d'][...,2],reliable_visible=torch.from_numpy(O),
                    image_size=obs.image_size,frame_ids=obs.frame_ids,timestamps=obs.timestamps,fallback_reason=fallback)
                file=folder/'episode.pt';tmp=file.with_suffix('.partial');torch.save(ep,tmp);tmp.replace(file)
                write(receipt,dict(**common,status='fallback' if fallback else 'ready',episode=str(file),
                    episode_sha256=sha(file),pixel_sha256=original['pixel_sha256'],support=support_info,
                    fallback_reason=fallback,association_evidence=evidence,seconds=time.monotonic()-start))
            except (AdaptationFailure,torch.cuda.OutOfMemoryError) as exc:
                torch.cuda.empty_cache()
                write(receipt,dict(**common,status='input_failure',reason=str(exc),seconds=time.monotonic()-start))
            print('external prepared',job['track'],job['id'],read(receipt)['status'],flush=True)
    a.close()


def load_input(job):
    file=EXTERNAL/'inputs'/job['track']/job['id']/'receipt.json';r=read(file)
    if r['binding']!=binding() or r['plan_sha256']!=sha(EXTERNAL/'plan.json'):raise ValueError('External input provenance differs')
    if r['status']=='input_failure':return None,r
    if sha(r['episode'])!=r['episode_sha256']:raise ValueError('External input checksum differs')
    ep=torch.load(r['episode'],map_location='cpu',weights_only=True)
    if ep.get('contains_labels') is not False:raise ValueError('External episode contains labels')
    return restrict_recovery_observations(ep),r


def infer(model='fixed',rank=0,workers=1,track=None,limit=None):
    precision();verify_seal();verify_input_review();cfg=read(OUT/'protocol/online.json');a=GEMAdapter(config())
    checkpoint=basis_checkpoint(a,model);selected=jobs(track)
    if limit is not None:selected=selected[:limit]
    with forbid_labels():
        for job in selected[rank::workers]:
            start=time.monotonic();ep,inp=load_input(job);trace=[];failure=None
            folder=EXTERNAL/'predictions'/job['track']/model/job['id'];receipt=folder/'receipt.json'
            common=dict(id=job['id'],track=job['track'],sequence=job['sequence'],model=model,complete=True,
                binding=binding(),checkpoint_sha256=checkpoint,online_sha256=sha(OUT/'protocol/online.json'),
                input_receipt_sha256=sha(EXTERNAL/'inputs'/job['track']/job['id']/'receipt.json'),labels_read=False)
            if receipt.exists():
                old=read(receipt)
                if any(old.get(k)!=v for k,v in common.items()):raise ValueError('External prediction resume changed')
                continue
            if ep is None:write(receipt,dict(**common,status='input_failure',reason=inp['reason']));continue
            torch.cuda.reset_peak_memory_stats()
            try:
                if model=='g0':w=None
                else:w,trace=adapt_episode(a,ep,cfg)
                with torch.no_grad():p=a.reconstruct(ep['final'],w)
                if not all(torch.isfinite(x).all() for x in p['parameters'].values()):raise AdaptationFailure('Nonfinite adapted prediction')
            except (AdaptationFailure,torch.cuda.OutOfMemoryError) as exc:
                failure=str(exc)
                # Release the failed differentiation graph before the frozen
                # fallback; an exception traceback otherwise keeps it alive.
                exc.__traceback__=None;gc.collect();torch.cuda.empty_cache()
                try:
                    with torch.no_grad():p=a.reconstruct(ep['final'],None)
                except torch.cuda.OutOfMemoryError:
                    write(receipt,dict(**common,status='numerical_failure',reason='Whole-sequence frozen fallback OOM'));torch.cuda.empty_cache();continue
            if not all(torch.isfinite(x).all() for x in p['parameters'].values()):
                write(receipt,dict(**common,status='numerical_failure',reason='Nonfinite frozen fallback'));continue
            values={k:v.detach().cpu().numpy() for k,v in p['parameters'].items()}
            values.update(root_world=p['root_world'].cpu().numpy(),projected_uv=p['uv'].cpu().numpy(),
                frame_ids=ep['frame_ids'].numpy(),timestamps=ep['timestamps'].numpy())
            folder.mkdir(parents=True,exist_ok=True);file=folder/'body.npz';tmp=file.with_suffix('.partial')
            with tmp.open('wb') as stream:np.savez_compressed(stream,**values)
            tmp.replace(file)
            write(receipt,dict(**common,status='fallback' if failure else 'ready',fallback_reason=failure,
                prediction_sha256=sha(file),trace=trace,seconds=time.monotonic()-start,
                peak_gib=torch.cuda.max_memory_allocated()/1024**3))
            print('external inferred',model,job['track'],job['id'],flush=True)
    a.close()


def verify_input_review():
    review=read(EXTERNAL/'input_audit/review.json')
    if not review['approved'] or review['plan_sha256']!=sha(EXTERNAL/'plan.json'):
        raise ValueError('External input image review missing')
    for file,expected in review['sheets'].items():
        if sha(file)!=expected:raise ValueError('External reviewed image changed')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','prepare','infer'])
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--model',default='fixed');p.add_argument('--track');p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.stage=='plan':make_plan()
    elif args.stage=='prepare':prepare(args.rank,args.workers,args.track,args.limit)
    else:infer(args.model,args.rank,args.workers,args.track,args.limit)


if __name__=='__main__':main()
