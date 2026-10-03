"""Recovery from physically erased image bands with fresh frozen proposals."""
from dataclasses import replace
import torch
from motionttt.contracts import Episode, RecoveryTask, RecoveryTargets, MaskedTask
from motionttt.observations.pixel_occlusion import rectangle_at, points_in_rectangles, extract_local, BANDS
from motionttt.observations.corruption import permitted_context, assert_feature_permission
from motionttt.observations.reliability import reliable_mask, ReliabilityConfig
from motionttt.backbones.proposal_cache import task_fingerprint, tensor_fingerprint
from motionttt.data.episodes import InsufficientObservations


def _prepare_local_deployment(obs, config, extractor, seed):
    if extractor is None: raise ValueError('Local pixel protocol requires a genuine RGB extractor')
    if (obs.metadata or {}).get('timestamps_verified') is not True:
        raise ValueError('Local protocol requires verified physical timestamps')
    if config.deployment_mask is not None: raise ValueError('Use fixed image bands, not hidden vertex masks')
    deployment=[] if config.deployment_seconds==0 else [rectangle_at(obs,config.deployment_seconds,seed+1,config.local_band)]
    # All-vertex requests are calibration permissions, not clean-video reliability.
    requested=obs.frame_valid[:,None].expand_as(obs.confidence).clone()
    deployed=extract_local(extractor,obs,requested,deployment,seed=seed+10,margin=config.pixel_margin)
    O=reliable_mask(deployed,ReliabilityConfig(config.min_confidence,
        config.max_speed_pixels_per_second,config.allow_diagnostic_visibility))
    deployed=replace(deployed,reliable_visible=O,rgb_paths=obs.rgb_paths)
    targets=RecoveryTargets.from_observations(deployed)
    H=~O
    return deployed,targets,H,O,deployment



def _require_masked_evidence(context, minimum_points):
    # Permissions from deployed O are not evidence in a newly masked RGB pass.
    # Upstream reprojection guidance divides by the positive point count.
    evidence = (context.allowed & (context.confidence > 0)
                & torch.isfinite(context.uv).all(-1) & context.frame_valid[:, None])
    count = int(evidence.sum())
    if count < max(1, int(minimum_points)):
        raise InsufficientObservations(
            f'Masked RGB task has insufficient fresh dense evidence: {count} points')


def _make_local_task(obs,provider,config,extractor,cache,H,O,V,allowed,rectangles,task_seed):
    try:
        fresh=extract_local(extractor,obs,allowed,rectangles,seed=task_seed+10,margin=config.pixel_margin)
    except ValueError as error:
        # These two declared frontend outcomes mean absent evidence. Numerical,
        # calibration and contract errors must still stop the pipeline.
        if str(error) not in (
            'No permitted person was detected; dense correspondences cannot be fabricated',
            'No permitted real RGB frame is available for extraction',
        ):
            raise
        raise InsufficientObservations('Masked RGB task has no permitted evidence: '+str(error)) from error
    # Fixed permission set; absent detections remain zero-valued observations.
    context=permitted_context(replace(fresh,reliable_visible=allowed),allowed,'rgb_local_occlusion')
    assert_feature_permission(context,'rgb_local_occlusion')
    _require_masked_evidence(context,config.min_context_points)
    metadata={'identity':{'clip_id':obs.clip_id,'person_id':obs.person_id,'source_group':obs.source_group},
        'extractor':extractor.fingerprint(),'pixel_rectangles':[r.__dict__ for r in rectangles],
        'pixel_exclusion_margin':config.pixel_margin,'masker_version':1,
        'body_time_masks':{k:tensor_fingerprint(x) for k,x in {'H':H,'O':O,'V':V,'allowed':allowed}.items()}}
    if cache is None:
        key,_=task_fingerprint(context,provider,task_seed,'rgb_local_occlusion',metadata)
        with torch.no_grad(): proposal=provider.reconstruct(context.detached(),seed=int(task_seed)).detached()
    else:
        proposal,key=cache.get_or_compute(context,provider,seed=int(task_seed),protocol='rgb_local_occlusion',metadata=metadata)
    plan={'seed':task_seed,'pixel_rectangles':metadata['pixel_rectangles'],'cache_key':key}
    return MaskedTask(proposal,context,key,'rgb_local_occlusion').validate(),plan


def make_local_final_task(obs,provider,config,*,extractor,cache=None,seed=0):
    """Static/fallback inference erases D and rebuilds O without requiring M or V."""
    deployed,targets,H,O,deployment=_prepare_local_deployment(obs,config,extractor,seed)
    V=torch.zeros_like(O)
    task,_=_make_local_task(obs,provider,config,extractor,cache,H,O,V,O,deployment,seed+3000)
    return task,targets,H,O,V


def build_local_episode(obs, provider, config, *, extractor, cache=None, seed=0, labels=None):
    if config.support_count < 1 or config.check_seconds <= 0: raise ValueError('Invalid recovery budget')
    deployed,targets,H,O,deployment=_prepare_local_deployment(obs,config,extractor,seed)
    def sample(available,seconds,local_seed):
        bands=tuple(BANDS)
        for attempt in range(config.max_sampling_attempts):
            band=bands[(local_seed+attempt)%len(bands)]
            try: rect=rectangle_at(obs,seconds,local_seed+attempt*997,band)
            except ValueError as error: raise InsufficientObservations(str(error)) from error
            mask=available & points_in_rectangles(deployed.uv,obs.image_size,[rect])
            anchors=(available & ~mask).sum(-1)>=3
            mask &= anchors[:,None]
            if int(mask.sum())>=config.min_target_points and int((available & ~mask).sum())>=config.min_context_points:
                return rect,mask
        raise InsufficientObservations('No fixed local band has sufficient reliable targets and kept anchors')
    vrect,V=sample(O,config.check_seconds,seed+2)
    A=O & ~V
    plans=[]
    def make(allowed,rectangles,task_seed):
        task,plan=_make_local_task(obs,provider,config,extractor,cache,H,O,V,allowed,rectangles,task_seed)
        plans.append(plan)
        return task
    support=[]
    for i in range(config.support_count):
        rect,M=sample(A,config.support_seconds[i%len(config.support_seconds)],seed+100+i)
        support.append(RecoveryTask(make(A & ~M,deployment+[vrect,rect],seed+1000+i),M))
    query=make(A,deployment+[vrect],seed+2000)
    final=make(O,deployment,seed+3000)
    episode=Episode(support,query,final,targets,H,O,V,labels).validate()
    return episode,{'deployment_rectangles':[r.__dict__ for r in deployment],
        'check_rectangle':vrect.__dict__,'tasks':plans,'reliable_points':int(O.sum()),
        'reliable_frames':int(O.any(-1).sum()),'pixel_erasure_verified':True,
        'natural_visibility_verified':False,'contains_labels':False}
