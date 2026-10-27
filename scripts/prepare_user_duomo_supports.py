"""Explicit user-only 2D support feasibility migration; frozen helper/observations.

Strict missing-limb selection has no support when that limb was never reliable.
This wrapper tries declared shorter windows and other observable limbs using only
RGB-derived reliable 2D evidence. Formal checkpoints, losses and LR are unchanged.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_user_motion_video as stable


def prepare(source,output):
    source=source.resolve(); output=output.resolve()
    old=json.loads((source/'plan.json').read_text());p=copy.deepcopy(old)
    if stable.sha(ROOT/'scripts/prepare_user_motion_video.py')!=old['preparation_source_sha256']:
        raise ValueError('Frozen RGB preparation helper changed')
    output.mkdir(parents=True,exist_ok=True)
    p['parent_plan_path']=str(source/'plan.json');p['parent_plan_sha256']=stable.sha(source/'plan.json')
    p['support_selection_wrapper_sha256']=stable.sha(__file__)
    p['support_selection_policy']=dict(initial='Native missing limb/durations',
        fallback='same limb shortened first; then other limbs by decreasing reliable 2D count, part-id tie',
        duration_pairs=[[.5,1.],[.25,.5],[.25,.25]],criteria='two valid limb_raster support masks; no 3D reads')
    for job in p['jobs']:
        oldfolder=Path(job['folder']);newfolder=output/f"chunk{job['index']:03d}";newfolder.mkdir(exist_ok=True)
        job['folder']=str(newfolder);job['reused_observations']=str(oldfolder/'observations.npz')
        job['reused_observations_sha256']=stable.sha(oldfolder/'observations.npz')
        job['reused_observations_receipt_sha256']=stable.sha(oldfolder/'observations_receipt.json')
        for name in ('observations.npz','observations_receipt.json'):
            target=newfolder/name
            if target.exists():
                if stable.sha(target)!=stable.sha(oldfolder/name):raise ValueError('Existing reused file mismatch')
            else:os.link(oldfolder/name,target)
    path=output/'plan.json'
    if path.exists():
        if json.loads(path.read_text())!=p:raise ValueError('Immutable migrated plan mismatch')
    else:stable.write(path,p)
    print('Support feasibility plan prepared',output,flush=True)


def worker(output,index):
    import motionttt.ttt.support as support
    from motionttt.observations.raster_occlusion import limb_raster
    from motionttt.data.episodes import InsufficientObservations
    plan=json.loads((output/'plan.json').read_text())
    if stable.sha(__file__)!=plan['support_selection_wrapper_sha256']:
        raise ValueError('Support wrapper changed')
    job=plan['jobs'][index]
    if stable.sha(job['reused_observations'])!=job['reused_observations_sha256']:
        raise ValueError('Frozen input changed')
    original=support.missing_limb_and_duration
    seed=202610270000+index*100
    def feasible(obs,visible,parts):
        initial_part,initial_durations,initial=original(obs,visible,parts)
        counts={part:int(visible[:,parts==part].sum()) for part in (2,3,4,5)}
        ranked=sorted(counts,key=lambda part:(-counts[part],part))
        candidates=[(initial_part,initial_durations)]
        pairs=plan['support_selection_policy']['duration_pairs']
        candidates += [(initial_part,pair) for pair in pairs]
        candidates += [(part,pair) for part in ranked if part!=initial_part for pair in pairs]
        tried=[];seen=set()
        for part,durations in candidates:
            key=(part,tuple(durations))
            if key in seen:continue
            seen.add(key)
            entry=dict(part_id=part,durations=durations,reliable_part_count=counts[part])
            try:
                infos=[]
                for i,seconds in enumerate(durations):
                    _,target,info=limb_raster(obs,visible,parts,[part],seconds,seed+100+i*997)
                    infos.append(dict(target_points=int(target.sum()),interval=info))
                entry['valid']=True;entry['supports']=infos;tried.append(entry)
                selection=dict(initial_selection=initial,selected_part_id=part,durations=durations,
                    support_selection_policy=plan['support_selection_policy'],candidate_attempts=tried,
                    reliable_part_counts=counts,labels_read=False,
                    selection_inputs='original user RGB-derived reliable 2D observations and timestamps only',
                    wrapper_sha256=stable.sha(__file__),parent_observations_sha256=job['reused_observations_sha256'])
                return part,durations,selection
            except InsufficientObservations as exc:
                entry.update(valid=False,failure=str(exc));tried.append(entry)
        raise InsufficientObservations('No 2D-feasible support in declared limb/duration candidates: '+json.dumps(tried))
    support.missing_limb_and_duration=feasible
    try:stable.worker(output/'plan.json',index,'duomo')
    finally:support.missing_limb_and_duration=original


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['plan','worker'])
    p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--chunk-index',type=int)
    a=p.parse_args()
    if a.mode=='plan':prepare(a.source,a.output)
    else:worker(a.output,a.chunk_index)

if __name__=='__main__':main()
