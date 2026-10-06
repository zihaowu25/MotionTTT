"""Controlled physical support masks selected only from deployed observations."""
from dataclasses import replace
import hashlib,numpy as np,torch
from motionttt.observations.raster_occlusion import limb_raster
from motionttt.data.episodes import InsufficientObservations
from motionttt.ttt.support import missing_limb_and_duration

def descriptor(obs,visible,parts,first,stop,excluded,groups=None):
    uv=obs.uv.detach().cpu().numpy();allowed=visible.detach().cpu().numpy();pid=parts.cpu().numpy()
    frame_count=stop-first
    if frame_count<2:return None
    centers=[];scales=[]
    for t in range(first,stop):
        torso=uv[t,allowed[t]&(pid==1)]
        centers.append(np.median(torso,axis=0) if len(torso)>=4 else [np.nan,np.nan])
        scales.append(max(8.,float(np.sqrt(np.mean((torso-np.median(torso,axis=0))**2)))) if len(torso)>=4 else np.nan)
    centers=np.asarray(centers);scales=np.asarray(scales);good=np.isfinite(scales)
    if good.mean()<.8:return None
    grid=np.arange(frame_count)
    scales=np.interp(grid,grid[good],scales[good])
    centers=np.stack([np.interp(grid,grid[good],centers[good,j]) for j in range(2)],1)
    required=groups is not None;group_ids=list(groups) if required else [p for p in (0,2,3,4,5) if p!=excluded]
    columns=[];used=[]
    for p in group_ids:
        values=[]
        for i,t in enumerate(range(first,stop)):
            q=uv[t,allowed[t]&(pid==p)]
            values.append((np.median(q,axis=0)-centers[i])/scales[i] if len(q)>=4 else [np.nan,np.nan])
        values=np.asarray(values);valid=np.isfinite(values).all(-1)
        if valid.mean()<.8:
            if required:return None
            continue
        columns.append(np.stack([np.interp(np.linspace(0,frame_count-1,16),grid[valid],values[valid,j]) for j in range(2)],1));used.append(p)
    if not columns:return None
    position=np.concatenate(columns,1);velocity=np.diff(position,axis=0);direction=velocity/np.maximum(np.linalg.norm(velocity,axis=1,keepdims=True),1e-5)
    return {'vector':np.concatenate([position.ravel(),velocity.ravel(),direction.ravel()]),'groups':used}

def exact_raster(obs,available,parts,pid,first,stop,seed):
    valid=torch.zeros_like(obs.frame_valid);valid[first:stop]=True;temporary=replace(obs,frame_valid=valid)
    seconds=float((obs.timestamps[1:]-obs.timestamps[:-1]).median())*(stop-first)
    return limb_raster(temporary,available,parts,[pid],seconds,seed)

def select_masks(obs,visible,parts,job,deployment,key,seed,track='oracle_control',task_kind='interior'):
    partmatch,timematch,phase=key.split('_')
    estimated,durations,estimate=missing_limb_and_duration(obs,visible,parts)
    missing=job['part_id'] if track=='oracle_control' else estimated
    duration=job['duration'] if track=='oracle_control' else estimate['duration_seconds']
    duration=max(.25,min(2.,duration))
    choices=[missing] if partmatch=='same' else [p for p in (2,3,4,5) if p!=missing]
    if partmatch=='other':
        offset={11:0,29:1,47:2}[seed];choices=[choices[offset%len(choices)]]*2
    else:choices*=2
    seconds=[duration,duration] if timematch=='matched' else [max(.25,duration/2),min(2.,duration*2)]
    dt=float((obs.timestamps[1:]-obs.timestamps[:-1]).median());T=len(obs.frame_ids)
    # Reference includes only allowed body groups, never the actually missing limb.
    query=descriptor(obs,visible,parts,deployment['first_frame'],deployment['stop_frame'],missing)
    if query is None:raise InsufficientObservations('No common reliable motion descriptor around deployment')
    chosen=[];used=set()
    for i,(pid,seconds_i) in enumerate(zip(choices,seconds)):
        n=max(2,round(seconds_i/dt));candidates=[]
        for first in range(0,T-n+1,max(1,round(.1/dt))):
            stop=first+n
            if not bool(obs.frame_valid[first:stop].all()):continue
            d=descriptor(obs,visible,parts,first,stop,missing,query['groups'])
            if d is None:continue
            reliable=visible[first:stop,parts==pid].float().mean(-1)
            if int((reliable>=.5).sum())<.8*n:continue
            token=hashlib.sha256(f'{seed}:{i}:{pid}:{first}:{stop}'.encode()).hexdigest()
            candidates.append((float(np.mean((d['vector']-query['vector'])**2)),token,first,stop))
        candidates.sort(key=lambda x:((-x[0] if phase=='far' else x[0]),x[1]))
        for distance,token,first,stop in candidates:
            if (pid,first,stop) in used:continue
            # Interior and continuation trials need actual temporal context.
            if task_kind=='interior' and (first<1 or stop>=T):continue
            if task_kind=='continuation':
                if first<max(2,round(.25/dt)):continue
                stop=T  # limb suffix: all later observations of that limb erased
            try:
                if task_kind=='wholebody':
                    pieces=[exact_raster(obs,visible,parts,p,first,stop,seed+i)[0] for p in (0,1,2,3,4,5)]
                    mask=np.logical_or.reduce(pieces)
                    from motionttt.observations.raster_occlusion import points_in_raster
                    targets=visible&points_in_raster(obs.uv,mask);interval={'first_frame':first,'stop_frame':stop,'requested_seconds':(stop-first)*dt}
                else:mask,targets,interval=exact_raster(obs,visible,parts,pid,first,stop,seed+i)
            except InsufficientObservations:continue
            desired=targets[:,parts==pid].sum();total=targets.sum()
            chosen.append((mask,targets,{**interval,'selected_part':pid,'motion_distance':distance,'reliable_target_purity':float(desired/total) if total else None,'support_kind':task_kind,'requested_matched_seconds':seconds_i}))
            used.add((pid,first,stop));break
        else:raise InsufficientObservations(f'No {phase} reliable support for part {pid} at {seconds_i}s')
    return chosen,{'track':track,'oracle_control':track=='oracle_control','estimated_missing':estimate,'missing_part':missing,'descriptor_groups':query['groups'],'key':key,'seed':seed,'descriptor':'torso-normalized 2D part positions, velocity, direction; 16 samples; missing limb excluded'}
