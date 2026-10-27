"""Label-free user RGB preparation with explicit image-metadata camera assumption.

Finite 120-frame chunks preserve every source frame. No human labels, GT camera,
identity substitutions, or quality-driven support selection are used.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def write(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + '.partial')
    q.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'); q.replace(p)


def plan(video, output, chunk_frames):
    import av
    import cv2
    import numpy as np
    video = video.resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output / 'plan.json').exists():
        old = json.loads((output / 'plan.json').read_text())
        if old['video_sha256'] != sha(video) or old['chunk_frames'] != chunk_frames:
            raise ValueError('Existing immutable plan differs')
        print('Existing plan verified', flush=True); return
    dataset = video.parent
    frames = dataset / 'frames'; frames.mkdir(parents=True, exist_ok=True)
    paths, times, shapes = [], [], []
    with av.open(str(video)) as container:
        for i, frame in enumerate(container.decode(container.streams.video[0])):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Exact decoded PTS required')
            rgb = frame.to_ndarray(format='rgb24'); h, w = rgb.shape[:2]
            path = frames / f'{i:06d}.png'
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise IOError(path)
            paths.append(str(path)); times.append(float(frame.pts * frame.time_base)); shapes.append((w,h))
    if not paths or len(set(shapes)) != 1 or not np.all(np.diff(times) > 0):
        raise ValueError('Need fixed resolution and strictly increasing real PTS')
    w,h=shapes[0]; count=len(paths)
    cfg=json.loads((ROOT / 'configs/experiments/rgb_demo_debug.json').read_text())
    cfg.update(dataset_root='/kling_test/gen4/wuzihao08/datasets/MotionTTT',
               assets_root=str(ROOT/'assets'), frame_root=str(frames),
               temp_root=str(output/'extractor_tmp'), camera_source='fixed_uncalibrated_image_metadata_assumption',
               allow_diagnostic_camera=True,maximum_frames=None,person_id='user_test_primary_person',
               source_group='user-test-'+sha(video)[:16], ambiguous_frame_policy='exclude',
               geometry_consistency=True,geometry_shift_fraction=.03,geometry_consistency_max_fraction=.015,
               vitpose_batch_size=8,dense_batch_size=8,feature_batch_size=4)
    jobs=[]
    for index, owner_first in enumerate(range(0,count,chunk_frames)):
        stop=min(owner_first+chunk_frames,count)
        first=max(0,stop-chunk_frames) if stop-owner_first<chunk_frames else owner_first
        folder=output/f'chunk{index:03d}'; folder.mkdir(exist_ok=True)
        K=np.zeros((stop-first,3,3),np.float32); K[:,0,0]=K[:,1,1]=max(w,h)
        K[:,0,2]=w/2;K[:,1,2]=h/2;K[:,2,2]=1
        camera=folder/'camera.npz'
        np.savez_compressed(camera,K=K,T_camera_from_world=np.tile(np.eye(4,dtype=np.float32),(stop-first,1,1)),
                            image_size=np.tile([w,h],(stop-first,1)), frame_ids=np.arange(first,stop), timestamps=np.asarray(times[first:stop]))
        chunkcfg=dict(cfg,camera_file=str(camera)); write(folder/'frontend.json',chunkcfg)
        jobs.append(dict(id=f'USER_TEST__chunk{index:03d}', index=index,first_frame=first,stop_frame=stop,
                         ownership_first_frame=owner_first,ownership_stop_frame=stop,folder=str(folder),frontend=str(folder/'frontend.json'),frontend_sha256=sha(folder/'frontend.json'),
                         camera=str(camera),camera_sha256=sha(camera)))
    result=dict(schema_version=1,video=str(video),video_sha256=sha(video),frames=count,image_size=[w,h],
                rgb_paths=paths,timestamps=times,chunk_frames=chunk_frames,jobs=jobs,
                frame_sha256=[sha(p) for p in paths],preparation_source_sha256=sha(__file__),
                labels_available=False,labels_read=False,training_eligible=False,
                camera_source='fixed_uncalibrated_image_metadata_assumption',
                camera_definition='f=max(image_width,image_height); principal point=image center; extrinsics=identity',
                physical_world_trajectory_available=False,chunk_policy='120-frame contexts; final context backfilled to120; disjoint ownership; reset W/root per chunk; preserve650frames',
                target_selector='largest YOLO person box in each frame; tie byleft/top; identity may change at shot boundaries')
    write(output/'plan.json',result);print(json.dumps(dict(frames=count,chunks=len(jobs),width=w,height=h)),flush=True)


def tree(value,device):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().to(device)
    if isinstance(value,dict):return {k:tree(v,device) for k,v in value.items()}
    if isinstance(value,list):return [tree(v,device) for v in value]
    return value


def worker(planpath,index,stage):
    import cv2
    import numpy as np
    import torch
    from motionttt.backbones.external_rgb_extractor import factory,UpstreamRGBPlugin
    from motionttt.contracts import ObservationBundle,RecoveryTargets,RecoveryTask,MaskedTask,Episode
    from motionttt.data.clip_dataset import save_observation_bundle,load_observation_bundle
    from motionttt.data.episode_bank import save_episode_bank
    from motionttt.observations.reliability import reliable_mask,ReliabilityConfig
    from motionttt.observations.raster_occlusion import limb_raster,extract_raster,save_mask,points_in_raster
    from motionttt.observations.corruption import permitted_context
    from motionttt.paths import ProjectPaths
    from motionttt.workflow import provider_from_config
    from motionttt.backbones.diffusion_adapter import DiffusionAdapter
    from motionttt.ttt.support import missing_limb_and_duration
    from motionttt.data.episodes import InsufficientObservations
    torch.set_num_threads(2); torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    p=json.loads(planpath.read_text());job=p['jobs'][index];folder=Path(job['folder'])
    if sha(p['video']) != p['video_sha256'] or sha(__file__) != p['preparation_source_sha256']:
        raise ValueError('Plan/source changed')
    if sha(job['frontend']) != job['frontend_sha256'] or sha(job['camera']) != job['camera_sha256']:
        raise ValueError('Calibration/config changed')
    paths=p['rgb_paths'][job['first_frame']:job['stop_frame']]
    if any(sha(path)!=expected for path,expected in zip(paths,p['frame_sha256'][job['first_frame']:job['stop_frame']])):
        raise ValueError('RGB changed')
    cfg=json.loads(Path(job['frontend']).read_text()); frontend=factory(cfg)
    class UserRGBPlugin(UpstreamRGBPlugin):
        def configuration_fingerprint(self):
            import copy
            value=copy.deepcopy(super().configuration_fingerprint())
            value['user_video_selector']=dict(rule=p['target_selector'],source_sha256=sha(__file__),
                                             selected_from_current_masked_rgb_only=True,tracking=False)
            return value
        def _boxes_from_masked_pixels(self,frames):
            # Explicit user-video identity protocol: no GT or reference-render boxes.
            tracker=self.models['tracker_class'](str(self.resources['yolo']))
            tracker.yolo.model.eval()
            for parameter in tracker.yolo.model.parameters():parameter.requires_grad_(False)
            boxes=torch.zeros(len(frames),4,dtype=torch.float32)
            seen=torch.zeros(len(frames),dtype=torch.bool);counts=[]
            bgr=[cv2.cvtColor(frame,cv2.COLOR_RGB2BGR) for frame in frames]
            for index,result in enumerate(tracker.yolo.predict(bgr,stream=True,classes=[0],conf=.5,
                                                               batch=8,verbose=False,device=0)):
                detections=result.boxes.xyxy.detach().cpu().float()
                counts.append(len(detections))
                if len(detections):
                    area=(detections[:,2]-detections[:,0])*(detections[:,3]-detections[:,1])
                    order=sorted(range(len(detections)),key=lambda i:(-float(area[i]),float(detections[i,0]),float(detections[i,1])))
                    boxes[index]=detections[order[0]];seen[index]=True
            if len(counts)!=len(frames):raise RuntimeError('Detector/frame count mismatch')
            if not hasattr(self,'selection_passes'):self.selection_passes=[]
            self.selection_passes.append(dict(people_detected=counts,selected_boxes=boxes.tolist(),detected=seen.tolist()))
            return boxes,seen
    frontend.plugin=UserRGBPlugin(cfg);frontend.masked_extractor.plugin=frontend.plugin
    obsfile=folder/'observations.npz'; start=time.monotonic()
    if stage=='observations':
        if (folder/'observations_receipt.json').exists():
            r=json.loads((folder/'observations_receipt.json').read_text())
            if sha(obsfile)!=r['observations_sha256']:raise ValueError('Observation changed')
            print('Existing observations verified',job['id'],flush=True);return
        frames=[cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB) for path in paths]
        with np.load(job['camera'],allow_pickle=False) as z:camera={k:torch.from_numpy(z[k].copy()) for k in z.files}
        ids=camera['frame_ids'].long();valid=torch.ones(len(ids),dtype=torch.bool)
        calibration={k:camera[k].float() for k in ('K','image_size')}
        calibration.update(frame_ids=ids,frame_valid=valid,allowed_mask=torch.ones(len(ids),595,dtype=torch.bool))
        evidence=frontend.plugin(torch.from_numpy(np.stack(frames)),calibration)
        joint=torch.load(frontend.plugin.resources['joint_regressor'],map_location='cpu',weights_only=True)
        if joint.is_sparse:joint=joint.to_dense()
        joint=joint.float(); root=joint[12]/joint[12].sum()
        obs=ObservationBundle(clip_id=job['id'],person_id='user_test_primary_person',source_group='user-test-'+p['video_sha256'][:16],
            uv=evidence.uv,confidence=evidence.confidence,reliable_visible=evidence.reliable_visible,K=camera['K'].float(),
            T_camera_from_world=camera['T_camera_from_world'].float(),image_size=camera['image_size'].float(),
            timestamps=camera['timestamps'].double(),frame_ids=ids,frame_valid=valid,root_weights=root,
            features=evidence.features,rgb_paths=tuple(paths),joint_regressor=joint,
            metadata=dict(protocol='real_rgb_component_extraction',camera_source=p['camera_source'],diagnostic_only=True,
                          camera_sha256=job['camera_sha256'],timestamps_verified=True,timestamp_source='decoded_video_pts',
                          video_sha256=p['video_sha256'],training_eligible=False,natural_visibility_verified=False,
                          reliability_source=evidence.reliability_source,reliability_is_diagnostic=True,
                          target_identity_protocol=p['target_selector'],
                          frontend_fingerprint=frontend.masked_extractor.fingerprint())).validate()
        O=reliable_mask(obs,ReliabilityConfig(min_confidence=0.,allow_diagnostic_visibility=True))
        fp=O.any(-1);features=obs.features.clone();features[~fp]=0
        obs=replace(obs,reliable_visible=O,feature_allowed=fp,features=features).validate()
        save_observation_bundle(obs,obsfile)
        write(folder/'observations_receipt.json',dict(complete=True,labels_read=False,plan_sha256=sha(planpath),
              observations=str(obsfile),observations_sha256=sha(obsfile),reliable_counts=O.sum(-1).tolist(),
              feature_shape=list(features.shape),seconds=time.monotonic()-start,
              weight_verification=frontend.plugin.weight_verification,target_selection_passes=frontend.plugin.selection_passes))
        print('Observations complete',job['id'],int(O.sum()),flush=True);return
    if (folder/'duomo_input.json').exists():
        r=json.loads((folder/'duomo_input.json').read_text())
        if sha(r['bank']) != r['bank_sha256'] or sha(r['cache']) != r['cache_sha256']:raise ValueError('Bank changed')
        print('Existing DuoMo preparation verified',job['id'],flush=True);return
    obs=load_observation_bundle(obsfile).to('cuda'); O=obs.reliable_visible
    parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda')
    pid,durations,selection=missing_limb_and_duration(obs,O,parts)
    zero=np.zeros((len(obs.frame_ids),int(obs.image_size[0,1]),int(obs.image_size[0,0])),bool)
    save_mask(folder/'deployment.npz',zero)
    sourcecfg=json.loads((ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/frontend.json').read_text())
    provider=provider_from_config(sourcecfg,ProjectPaths.load(),torch.device('cuda')); adapter=DiffusionAdapter(provider,rank=96)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    def task(evidence,allowed,seed):
        evidence=replace(evidence,reliable_visible=allowed)
        context=permitted_context(evidence,allowed,'rgb_local_occlusion')
        proposal=provider.reconstruct(context,seed=seed)
        return MaskedTask(proposal,context,'user:'+p['video_sha256']+':'+str(seed),'rgb_local_occlusion').validate()
    seed=202610270000+index*100
    final=task(obs,O,seed+3000); supports=[];infos=[];failure=None
    for i,seconds in enumerate(durations):
        try:
            S,M,interval=limb_raster(obs,O,parts,[pid],seconds,seed+100+i*997)
            fresh=extract_raster(frontend.masked_extractor,obs,O&~M,S,seed=seed+1000+i,margin=2)
            # Save actual support pixels for independent GENMO extraction and review.
            supportpaths=[];dest=Path(p['video']).parent/'support_frames'/f'chunk{index:03d}'/f'support{i}'
            dest.mkdir(parents=True,exist_ok=True)
            for local,path in enumerate(paths):
                image=cv2.imread(path);image[S[local]]=0;target=dest/Path(path).name
                if not cv2.imwrite(str(target),image):raise IOError(target)
                supportpaths.append(str(target))
            fresh=replace(fresh,rgb_paths=tuple(supportpaths))
            save_observation_bundle(fresh,folder/f'support_{i}_observations.npz')
            save_mask(folder/f'support_{i}.npz',S)
            st=task(fresh,O&~M,seed+1000+i);supports.append(RecoveryTask(st,M))
            infos.append(dict(index=i,part_id=pid,duration_seconds=seconds,interval=interval,
                              mask_path=str(folder/f'support_{i}.npz'),mask_sha256=sha(folder/f'support_{i}.npz'),
                              observations=str(folder/f'support_{i}_observations.npz'),target_points=int(M.sum()),
                              rgb_paths=supportpaths))
        except (InsufficientObservations, ValueError) as exc:
            if not isinstance(exc, InsufficientObservations) and str(exc) not in ('No permitted real RGB frame is available for extraction','No permitted person was detected; dense correspondences cannot be fabricated'):
                raise
            failure=f'{type(exc).__name__}: {exc}';supports=[];break
    ep=Episode(supports,final,final,RecoveryTargets.from_observations(obs),~O,O,torch.zeros_like(O),None).validate()
    metadata=dict(contains_labels=False,job_id=job['id'],selection=selection,support=infos,fallback_reason=failure,
                  plan_sha256=sha(planpath),camera_source=p['camera_source'],user_video=True)
    save_episode_bank(folder/'episode.pt',ep,metadata)
    caches={}
    for name,t,sd in [('final',final,seed+3000)]+[(f'support_{i}',s.task,seed+1000+i) for i,s in enumerate(supports)]:
        caches[name]=adapter.prepare(t,sd)
        error=float((caches[name]['baseline_mesh']-t.proposal.mesh_world()).abs().max())
        if error>=1e-5:raise RuntimeError(f'Cache/frozen proposal mismatch {error}')
    torch.save(dict(contains_labels=False,bank_sha256=sha(folder/'episode.pt'),caches=tree(caches,'cpu')),folder/'cache.pt')
    result=dict(status='ready' if supports else 'fallback',bank=str(folder/'episode.pt'),bank_sha256=sha(folder/'episode.pt'),
                cache=str(folder/'cache.pt'),cache_sha256=sha(folder/'cache.pt'),observations=str(obsfile),
                observations_sha256=sha(obsfile),metadata=metadata,labels_read=False,seconds=time.monotonic()-start,
                source_frame_ids=obs.frame_ids.cpu().tolist())
    write(folder/'duomo_input.json',result);adapter.close();print('DuoMo preparation complete',job['id'],result['status'],failure,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['plan','worker'])
    parser.add_argument('--video',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--chunk-frames',type=int,default=120);parser.add_argument('--chunk-index',type=int)
    parser.add_argument('--stage',choices=['observations','duomo'],default='observations');args=parser.parse_args()
    if args.mode=='plan':plan(args.video,args.output,args.chunk_frames)
    else:worker(args.output/'plan.json',args.chunk_index,args.stage)

if __name__=='__main__':main()
