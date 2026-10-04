"""Image-space limb masks and fresh evidence. This module never accepts 3D labels."""
from dataclasses import replace
import hashlib
import math
import cv2
import numpy as np
import torch

MASKER_VERSION = 'single_limb_pca_capsules_v2'

def mask_digest(mask):
    mask=np.asarray(mask,dtype=np.bool_)
    return hashlib.sha256(str(mask.shape).encode()+np.packbits(mask).tobytes()).hexdigest()

def save_mask(path,mask):
    np.savez_compressed(path,shape=np.asarray(mask.shape),packed=np.packbits(mask),sha256=mask_digest(mask))

def load_mask(path):
    with np.load(path,allow_pickle=False) as z:
        shape=tuple(z['shape'].tolist());m=np.unpackbits(z['packed'],count=int(np.prod(shape))).reshape(shape).astype(bool)
        if mask_digest(m)!=str(z['sha256']):raise ValueError('Raster checksum mismatch')
    return m

def points_in_raster(uv,mask,margin=0):
    """Integer pixel lookup, excluding out-of-frame points; optional image dilation."""
    mask=np.asarray(mask,dtype=np.bool_)
    if mask.ndim!=3 or len(mask)!=len(uv):raise ValueError('Raster must have shape [T,H,W]')
    if int(margin)!=margin or margin<0:raise ValueError('Margin must be a nonnegative integer')
    margin=int(margin)
    if margin:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*margin+1,2*margin+1))
        mask=np.stack([cv2.dilate(x.astype(np.uint8),kernel)>0 for x in mask])
    q=uv.detach().cpu().numpy();T,H,W=mask.shape;finite=np.isfinite(q).all(-1)
    xy=np.floor(np.nan_to_num(q,nan=-1,posinf=-1,neginf=-1)).astype(np.int64)
    valid=finite&(xy[...,0]>=0)&(xy[...,0]<W)&(xy[...,1]>=0)&(xy[...,1]<H)
    hit=mask[np.arange(T)[:,None],np.clip(xy[...,1],0,H-1),np.clip(xy[...,0],0,W-1)]&valid
    return torch.as_tensor(hit,device=uv.device)

def limb_raster(obs,available,parts,part_ids,seconds,seed,padding=4):
    """Three PCA-binned capsules following reliable 2D estimates of one limb.

    A torso mask can be used only as an independent check. No hidden 2D values
    participate: callers must supply deployed observations and permissions for S.
    """
    from motionttt.data.episodes import InsufficientObservations
    uv=obs.uv.detach().cpu().numpy();avail=available.detach().cpu().numpy()
    ids=np.isin(parts.detach().cpu().numpy(),part_ids);T,N=avail.shape
    W,H=map(int,obs.image_size[0].tolist());dt=float((obs.timestamps[1:]-obs.timestamps[:-1]).median());n=round(seconds/dt)
    starts=torch.randperm(max(1,T-n+1),generator=torch.Generator().manual_seed(seed)).tolist()
    for first in starts:
        if first+n>T or not bool(obs.frame_valid[first:first+n].all()):continue
        mask=np.zeros((T,H,W),dtype=bool);covered=0
        for t in range(first,first+n):
            q=uv[t,avail[t]&ids&(obs.confidence[t].detach().cpu().numpy()>0)]
            q=q[np.isfinite(q).all(-1)]
            if len(q)<4:continue
            center=q.mean(0);_,axes=np.linalg.eigh(np.cov((q-center).T));axis=axes[:,-1];normal=np.array([-axis[1],axis[0]])
            along=(q-center)@axis;edges=np.quantile(along,[0,1/3,2/3,1]);nodes=[];radii=[]
            for i in range(3):
                local=q[(along>=edges[i])&(along<=edges[i+1])]
                if not len(local):continue
                node=np.median(local,axis=0);radius=float(np.quantile(np.abs((local-node)@normal),.95))+padding
                nodes.append(np.rint(node).astype(int));radii.append(max(padding,math.ceil(radius)))
            canvas=np.zeros((H,W),np.uint8)
            for node,radius in zip(nodes,radii):cv2.circle(canvas,tuple(node),radius,1,-1)
            for i in range(len(nodes)-1):cv2.line(canvas,tuple(nodes[i]),tuple(nodes[i+1]),1,2*max(radii[i:i+2]))
            mask[t]=canvas.astype(bool);covered+=1
        if covered<.8*n:continue
        M=available&points_in_raster(obs.uv,mask)
        if int(M.sum())<32 or int((available&~M).sum())<4:continue
        return mask,M,{'first_frame':first,'stop_frame':first+n,'requested_seconds':seconds,'raster_frames':covered,'target_part_ids':list(part_ids),'available_target_points':int(M.sum()),'mask_sha256':mask_digest(mask),'masker_version':MASKER_VERSION}
    raise InsufficientObservations('No reliable single-limb interval for '+str(part_ids)+' at '+str(seconds)+' seconds')

def extract_raster(extractor,obs,allowed,mask,*,seed=0,margin=2,photometric=1.):
    """Only physically erased RGB and closed camera/permission fields reach plugin."""
    obs.validate();mask=np.asarray(mask,dtype=bool)
    if allowed.dtype!=torch.bool or allowed.shape!=obs.confidence.shape:raise ValueError('Bad permission shape')
    if bool((allowed&~obs.frame_valid[:,None]).any()):raise ValueError('Permission includes padding')
    if not math.isfinite(photometric) or photometric<=0:raise ValueError('Invalid photometric factor')
    frames=[]
    for i,path in enumerate(obs.rgb_paths):
        W,H=map(int,obs.image_size[i].tolist());frame=cv2.imread(str(path)) if bool(obs.frame_valid[i]) else np.zeros((H,W,3),np.uint8)
        if frame is None:raise FileNotFoundError(path)
        if frame.shape[:2]!=(H,W):raise ValueError('RGB/calibration size mismatch')
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    if len(frames)!=len(obs.frame_ids) or len({f.shape for f in frames})!=1:raise ValueError('Fixed real RGB required')
    rgb=np.stack(frames)
    if mask.shape!=rgb.shape[:3]:raise ValueError('Raster/RGB mismatch')
    rgb=np.clip(rgb.astype(np.float32)*photometric,0,255).astype(np.uint8);rgb[mask]=0
    rgb=torch.from_numpy(rgb)
    calibration={'K':obs.K.detach().cpu(),'image_size':obs.image_size.detach().cpu(),'frame_ids':obs.frame_ids.detach().cpu(),'frame_valid':obs.frame_valid.detach().cpu(),'allowed_mask':allowed.detach().cpu(),'seed':int(seed)}
    evidence=extractor._extract_evidence(rgb,obs,allowed,calibration,int(seed));device=obs.uv.device
    uv=evidence.uv.to(device);conf=evidence.confidence.to(device)
    valid=allowed&evidence.reliable_visible.to(device)&~points_in_raster(uv,mask,margin)
    fp=allowed.any(-1)&obs.frame_valid&rgb.flatten(1).any(-1).to(device=device,dtype=torch.bool)
    features=None if evidence.features is None else evidence.features.to(device).clone()
    if features is not None:features[~fp]=0
    meta={**(obs.metadata or {}),'protocol':'rgb_local_occlusion','reliability_source':evidence.reliability_source,'reliability_is_diagnostic':True,'natural_visibility_verified':False,'pixel_erasure_verified':True,'raster_mask_sha256':mask_digest(mask),'masker_version':MASKER_VERSION,'photometric':photometric,'extractor_fingerprint':extractor.fingerprint()}
    return replace(obs,uv=torch.where(valid[...,None],uv,torch.zeros_like(uv)),confidence=torch.where(valid,conf,torch.zeros_like(conf)),reliable_visible=valid,features=features,feature_allowed=fp,rgb_paths=(),metadata=meta).validate()
