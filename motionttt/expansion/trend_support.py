"""Trend tasks use observed query intervals; whole-body gaps stay interior."""
import numpy as np
from .observed_support import select_observed_masks
from .support import exact_raster
from motionttt.observations.raster_occlusion import points_in_raster

def select_trend_masks(obs,visible,parts,job,deployment,key,seed,track='observed_e3',task_kind='interior'):
    query_kind='interior' if task_kind=='wholebody' else task_kind
    masks,receipt=select_observed_masks(obs,visible,parts,{},None,key,seed,track,query_kind)
    if task_kind=='wholebody':
        result=[]
        for i,(_,_,info) in enumerate(masks):
            first,stop=info['first_frame'],info['stop_frame']
            assert first>0 and stop<len(obs.frame_ids)
            pieces=[exact_raster(obs,visible,parts,p,first,stop,seed+i)[0] for p in (0,1,2,3,4,5)]
            raster=np.logical_or.reduce(pieces);targets=visible&points_in_raster(obs.uv,raster)
            anchors=(visible&~targets).sum(-1)[first:stop]
            original=visible.sum(-1)[first:stop]
            covered=targets.sum(-1)[first:stop]
            coverage=covered.float()/original.clamp_min(1)
            result.append((raster,targets,dict(info,support_kind='wholebody',physical_task='near-wholebody capsule union, not guaranteed complete absence',observed_target_coverage_mean=float(covered.sum()/original.sum().clamp_min(1)),observed_target_coverage_min=float(coverage.min()),remaining_observation_min=int(anchors.min()),frames_without_original_anchors=int((anchors==0).sum()),strict_wholebody_absence=bool((anchors==0).all()),reliable_target_purity=float(targets[:,parts==info['selected_part']].sum()/targets.sum()) if targets.any() else None)))
        masks=result
    receipt.update(support_kind=task_kind,causal_prediction_claim=False)
    return masks,receipt
