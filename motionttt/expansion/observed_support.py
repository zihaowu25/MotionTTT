"""Observation-only query intervals. No synthetic deployment interval is consumed."""
import hashlib,torch
from motionttt.data.episodes import InsufficientObservations
from motionttt.ttt.support import missing_limb_and_duration
from .support import select_masks

def query_interval(obs,visible,parts):
    pid,_,estimate=missing_limb_and_duration(obs,visible,parts)
    absent=((visible[:,parts==pid].float().mean(-1)<.5)&obs.frame_valid).cpu().tolist()
    runs=[];start=None
    for index,value in enumerate(absent+[False]):
        if value and start is None:start=index
        elif not value and start is not None:
            if index-start>=2:runs.append((start,index))
            start=None
    if not runs:raise InsufficientObservations('No observed missing interval for motion matching')
    first,stop=min(runs,key=lambda r:(-(r[1]-r[0]),hashlib.sha256(f'{pid}:{r}'.encode()).hexdigest()))
    return {'first_frame':first,'stop_frame':stop,'inputs':'allowed visibility, frame validity and declared topology only','selected_part':pid}


def select_observed_masks(obs,visible,parts,job,_ignored_deployment,key,seed,track='observed_v2',task_kind='interior'):
    query=query_interval(obs,visible,parts)
    # Empty job proves that body-part and duration annotations are not accessed.
    result,receipt=select_masks(obs,visible,parts,{},query,key,seed,'observed',task_kind)
    receipt.update(track=track,observed_query=query,synthetic_deployment_annotation_used=False)
    return result,receipt
