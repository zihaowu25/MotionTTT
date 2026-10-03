"""Predeclared image bands; pixels are erased before any observation inference."""
from dataclasses import dataclass, replace
import math
import cv2
import numpy as np
import torch
from motionttt.observations.extraction import FixedImageRectangle

BANDS = {'upper': (.15,.20,.85,.52), 'lower': (.10,.52,.90,.85),
         'side': (.05,.15,.50,.85)}


def rectangle_at(obs, seconds, seed, band):
    if band not in BANDS or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('A fixed band and positive duration are required')
    real = obs.frame_valid.cpu(); times = obs.timestamps.cpu()
    diffs = times[1:]-times[:-1]
    dt = float(diffs[torch.isfinite(diffs)&(diffs>0)].median())
    starts = [i for i in range(len(times)) if bool(real[i]) and
              float(times[real][-1]-times[i])+dt+1e-6 >= seconds]
    if not starts: raise ValueError('Requested pixel-mask duration exceeds real clip')
    rng = torch.Generator().manual_seed(int(seed))
    first = starts[int(torch.randint(len(starts),(1,),generator=rng))]
    indices = torch.nonzero(real & (times>=times[first]) & (times<times[first]+seconds-1e-8)).flatten()
    if not len(indices) or not torch.equal(indices, torch.arange(first,int(indices[-1])+1)):
        raise ValueError('Pixel interval must consist of contiguous real frames')
    return FixedImageRectangle(BANDS[band], first, int(indices[-1])+1)


def points_in_rectangles(uv, sizes, rectangles, margin=0.):
    blocked = torch.zeros(uv.shape[:2],dtype=torch.bool,device=uv.device)
    for rect in rectangles:
        rect.validate(); x0,y0,x1,y1=rect.xyxy
        width,height=sizes.to(uv.device).unbind(-1)
        # Match integer raster boundaries exactly, including expansion for exclusion.
        left=(x0*width).floor()-margin; right=(x1*width).ceil()+margin
        top=(y0*height).floor()-margin; bottom=(y1*height).ceil()+margin
        inside=(uv[...,0]>=left[:,None]) & (uv[...,0]<right[:,None])
        inside &= (uv[...,1]>=top[:,None]) & (uv[...,1]<bottom[:,None])
        stop=len(uv) if rect.stop_frame is None else min(rect.stop_frame,len(uv))
        blocked[rect.first_frame:stop] |= inside[rect.first_frame:stop]
    return blocked


def extract_local(extractor, obs, allowed, rectangles=(), *, seed=0, margin=2.):
    """Only masked RGB and closed calibration reach the frozen plugin.

    This verifies raster erasure, not anatomical visibility of dense estimates.
    Neither original features nor original UV/confidence/reliability are read.
    Permission is supplied explicitly by the caller after deployment extraction.
    """
    obs.validate()
    if margin < 0 or not math.isfinite(margin): raise ValueError('Invalid exclusion margin')
    if allowed.dtype != torch.bool or allowed.shape != obs.confidence.shape:
        raise ValueError('allowed must be bool [T,N]')
    if bool((allowed & ~obs.frame_valid[:,None]).any()): raise ValueError('Permission includes padding')
    frames=[]
    for i,path in enumerate(obs.rgb_paths):
        width,height=map(int,obs.image_size[i].tolist())
        frame=cv2.imread(str(path)) if bool(obs.frame_valid[i]) else np.zeros((height,width,3),np.uint8)
        if frame is None: raise FileNotFoundError(path)
        if frame.shape[:2] != (height,width): raise ValueError('RGB/calibration size mismatch')
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    if len(frames)!=len(obs.frame_ids) or len({x.shape for x in frames})!=1:
        raise ValueError('Local extractor needs fixed-size real RGB paths')
    rgb=torch.from_numpy(np.stack(frames)).clone()
    h,w=rgb.shape[1:3]
    for rect in rectangles:
        rect.validate();x0,y0,x1,y1=rect.xyxy
        stop=len(rgb) if rect.stop_frame is None else min(rect.stop_frame,len(rgb))
        rgb[rect.first_frame:stop,int(y0*h):math.ceil(y1*h),int(x0*w):math.ceil(x1*w)]=0
    calibration={'K':obs.K.detach().cpu(),'image_size':obs.image_size.detach().cpu(),
        'frame_ids':obs.frame_ids.detach().cpu(),'frame_valid':obs.frame_valid.detach().cpu(),
        'allowed_mask':allowed.detach().cpu(),'seed':int(seed)}
    evidence=extractor._extract_evidence(rgb,obs,allowed,calibration,int(seed))
    device=obs.uv.device
    uv=evidence.uv.to(device); conf=evidence.confidence.to(device)
    valid=allowed & evidence.reliable_visible.to(device)
    valid &= ~points_in_rectangles(uv,obs.image_size,rectangles,margin)
    frame_permission=allowed.any(-1) & obs.frame_valid & rgb.flatten(1).any(-1).to(device=device,dtype=torch.bool)
    features=None if evidence.features is None else evidence.features.to(device).clone()
    if features is not None: features[~frame_permission]=0
    metadata={**(obs.metadata or {}),'protocol':'rgb_local_occlusion',
        'reliability_source':evidence.reliability_source,'reliability_is_diagnostic':True,
        'natural_visibility_verified':False,'pixel_erasure_verified':True,
        'pixel_rectangles':[r.__dict__ for r in rectangles], 'pixel_exclusion_margin':margin,
        'extractor_fingerprint':extractor.fingerprint()}
    return replace(obs,uv=torch.where(valid[...,None],uv,torch.zeros_like(uv)),
        confidence=torch.where(valid,conf,torch.zeros_like(conf)),reliable_visible=valid,
        features=features,rgb_paths=(),metadata=metadata,feature_allowed=frame_permission).validate()
