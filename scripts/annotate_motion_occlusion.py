"""Add audited deployment-occlusion timing/footprints to sealed 3D demos.

CPU display export only. No model/fast-weight loading, inference, or GT-based
selection. Existing sealed videos remain unchanged. Natural videos without D
annotations are explicitly marked unknown, never assigned fabricated intervals.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'scripts')]
from render_motion_demo import Encoder, font, read, sha, write
from render_motion_comparison import verify_video
from ttt_horizon_evaluate import load_bound
from ttt_horizon_panel import projection

BANNER = 88
AMBER = '#ffcc52'
BG = '#17202d'


def intervals(active):
    a = np.asarray(active,bool)
    bounds = np.diff(np.r_[False,a,False].astype(int))
    return [[int(s),int(e-1)] for s,e in zip(np.where(bounds==1)[0],np.where(bounds==-1)[0])]


def footprints(spec, old):
    assert sha(spec['case_json']) == spec['case_sha256'] == old['binding']['case_sha256'], 'Case binding changed'
    desc = read(spec['case_json']); n = old['frames']; cols = len(old['entries'])
    result = dict(annotated=desc['dataset']=='bedlam',active_frames=None,intervals_inclusive=[],
        boxes_cell_pixels=[None]*n,views_degrees=old['binding']['yaw_degrees'],
        definition='GT surface hit by original image-space deployment mask D, reprojected into fixed 3D display views; not a 3D occluder volume')
    if desc['dataset']!='bedlam':
        result.update(reason='No frame-level natural occlusion mask/time annotations; no invented rectangle',GT_loaded=False)
        return result
    from motionttt.observations.raster_occlusion import load_mask,points_in_raster
    from motionttt.data.clip_dataset import load_observation_bundle
    ref = desc['bindings']['deployment_mask']; obsref = desc['bindings']['observations']
    assert sha(ref['path'])==ref['sha256'] and sha(obsref['path'])==obsref['sha256']
    raster = load_mask(ref['path']); assert len(raster)==n
    active = raster.reshape(n,-1).any(1)
    full = load_bound(desc['bindings']['labels']['full']); sparse = load_bound(desc['bindings']['labels']['sparse'])
    assert np.array_equal(full['frame_ids'],np.asarray(old['source_frame_ids']))
    obs = load_observation_bundle(obsref['path'])
    uv,legal = projection(full['vertices_world'],obs.K.numpy(),obs.T_camera_from_world.numpy())
    hit = points_in_raster(torch.from_numpy(uv),raster).numpy()
    valid = sparse['label_valid'].any(1)
    if spec['backbone']=='duomo':
        hidden = hit & legal & (valid & obs.frame_valid.numpy())[:,None]
    else:
        cam = np.einsum('tij,tnj->tni',obs.T_camera_from_world.numpy()[:,:3,:3],full['vertices_world'])+obs.T_camera_from_world.numpy()[:,None,:3,3]
        hidden = hit & (cam[...,2]>.01) & valid[:,None]
    gt = full['vertices_world']-sparse['root_world'][:,None]
    b = old['binding']; rot0 = np.asarray(b['first_camera_R']).T
    w,h = old['width']//cols,464; scale=h/(2*b['orthographic_half_height_m'])
    boxes = [[] for _ in range(n)]
    for vi,deg in enumerate(b['yaw_degrees']):
        a = math.radians(deg); c,s=math.cos(a),math.sin(a)
        rot = rot0 @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
        q=gt@rot-np.asarray(b['view_centers'][vi])
        xy=q[...,:2]*scale+np.array([(w-1)/2,(h-1)/2])
        for t in range(n):
            if not active[t] or not hidden[t].any():boxes[t].append(None);continue
            p=xy[t,hidden[t]];lo=p.min(0)-8;hi=p.max(0)+8
            box=[max(4,int(math.floor(lo[0]))),max(4,int(math.floor(lo[1]))),min(w-5,int(math.ceil(hi[0]))),min(h-5,int(math.ceil(hi[1])))]
            assert box[0]<box[2] and box[1]<box[3],(t,vi,box)
            boxes[t].append(box)
    assert all(not any(x is not None for x in boxes[t]) for t in range(n) if not active[t])
    result.update(active_frames=active.tolist(),intervals_inclusive=intervals(active),boxes_cell_pixels=boxes,
        cell_width=w,cell_height=h,mask_binding=ref,observation_binding=obsref,
        GT_bindings=desc['bindings']['labels'],GT_loaded=True,
        hidden_vertex_count=hidden.sum(1).tolist(),same_GT_box_all_methods=True,
        pixel_center_mapping='x=(w-1)/2+qx*h/(2*ymag); y=(h-1)/2+qy*h/(2*ymag)')
    return result


def dashed(im, box):
    d=ImageDraw.Draw(im);x0,y0,x1,y1=map(int,box)
    for x in range(x0,x1,17):
        d.line((x,y0,min(x+10,x1),y0),fill=AMBER,width=3)
        d.line((x,y1,min(x+10,x1),y1),fill=AMBER,width=3)
    for y in range(y0,y1,17):
        d.line((x0,y,x0,min(y+10,y1)),fill=AMBER,width=3)
        d.line((x1,y,x1,min(y+10,y1)),fill=AMBER,width=3)
    # Label inside box; shape/geometry is never filled or obscured by a mask.
    tx,ty=x0+5,y0+4;d.text((tx,ty),'D',font=font(19),fill=AMBER,stroke_width=2,stroke_fill=BG)


def annotate_frame(raw,t,n,fps,ann,kind,cols):
    im=Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB))
    page=Image.new('RGB',(im.width,im.height+BANNER),BG);page.paste(im,(0,BANNER));d=ImageDraw.Draw(page)
    known=ann['annotated'];on=known and ann['active_frames'][t]
    if known:
        phases='; '.join(f'f{s}-{e} ({s/fps:.2f}-{(e+1)/fps:.2f}s)' for s,e in ann['intervals_inclusive'])
        state='D ON: OCCLUDED' if on else 'D OFF: no added deployment occlusion'
        label=state+'  |  '+phases
    else: label='NATURAL VIDEO | Occlusion timing/region not annotated (no inferred D box)'
    d.text((20,7),label,font=font(23 if im.width>1600 else 20),fill=AMBER if on else '#dce7f2')
    x0,y0,x1,y1=24,48,page.width-24,65;d.rectangle((x0,y0,x1,y1),fill='#344354')
    if known:
        for s,e in ann['intervals_inclusive']:
            d.rectangle((round(x0+s/n*(x1-x0)),y0,round(x0+(e+1)/n*(x1-x0)),y1),fill=AMBER)
    cursor=round(x0+(t+.5)/n*(x1-x0));d.line((cursor,y0-5,cursor,y1+5),fill='white',width=3)
    if on:
        boxes=ann['boxes_cell_pixels'][t]
        for vi,box in enumerate(boxes):
            if box is None:continue
            x0c,y0c,x1c,y1c=box
            if kind=='comparison':
                for j in range(cols):
                    dx=j*ann['cell_width'];dy=BANNER+156+vi*492
                    dashed(page,[x0c+dx,y0c+dy,x1c+dx,y1c+dy])
            else:
                w,h=ann['cell_width'],ann['cell_height'];sw=480;sh=round(480*h/w)
                dx=vi*480;dy=BANNER+122+(620-sh)//2
                # Same center-aware resize/paste transform as original single renderer.
                dashed(page,[(x0c+.5)*sw/w-.5+dx,(y0c+.5)*sh/h-.5+dy,
                             (x1c+.5)*sw/w-.5+dx,(y1c+.5)*sh/h-.5+dy])
    return page


def render_case(item,smoke=False):
    start=time.time();spec=read(item['spec']);assert sha(item['spec'])==item['spec_sha256']
    oldpath=Path(item['prior_output'])/'comparison_manifest.json';assert sha(oldpath)==item['prior_manifest_sha256'];old=read(oldpath);assert old['complete'];out=Path(item['output']);out.mkdir(parents=True,exist_ok=True)
    final=out/'comparison_manifest.json'
    if final.exists():
        z=read(final);assert z['complete'] and z['binding']['annotator_sha256']==sha(__file__);assert all(sha(out/p)==s for p,s in z['files'].items());return dict(case=item['case'],backbone=item['backbone'],complete=True,reused=True)
    ann=footprints(spec,old);write(out/'occlusion_annotations.json',ann);(out/'videos').mkdir(exist_ok=True);(out/'previews').mkdir(exist_ok=True)
    videos={'comparison':old['videos']['comparison'],'overlays':dict(old['videos']['overlays'])};sources=[('comparison',videos['comparison'])]+[('single',p) for p in videos['overlays'].values()]
    checks={};n=old['frames'];fps=old['fps'];cols=len(old['entries']);selected={0,n//2,n-1}
    for s,e in ann['intervals_inclusive']:selected.update([max(0,s-1),s,(s+e)//2,e,min(n-1,e+1)])
    for kind,rel in sources:
        source=Path(item['prior_output'])/rel;assert sha(source)==old['files'][rel]
        cap=cv2.VideoCapture(str(source));assert cap.isOpened();w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));count=0
        enc=Encoder(out/rel,w,h+BANNER,fps,(out/rel).with_suffix('.encode.log'))
        while True:
            ok,raw=cap.read()
            if not ok:break
            page=annotate_frame(raw,count,n,fps,ann,kind,cols);enc.push(page)
            if kind=='comparison' and count in selected:page.save(out/'previews'/f'comparison_source_f{old["source_frame_ids"][count]:06d}.jpg',quality=94)
            count+=1
            if smoke and count>=3:break
        cap.release();enc.close();assert count==(3 if smoke else n),(rel,count,n)
        checks[rel]=verify_video(out/rel,count)
    files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.suffix in ('.mp4','.jpg')};files['occlusion_annotations.json']=sha(out/'occlusion_annotations.json')
    binding=dict(old['binding']);binding.update(prior_render_binding=old['binding'],prior_manifest_sha256=sha(oldpath),
        spec_sha256=sha(item['spec']),annotator_sha256=sha(__file__),display='Same sealed 3D meshes plus yellow dashed GT-hidden-region boxes and exact D ON/OFF timeline',
        occlusion_annotations_sha256=sha(out/'occlusion_annotations.json'),occlusion_timing_from_actual_deployment_raster=True,
        natural_occlusion_without_annotation='Explicit unknown badge; no fabricated D boxes/timing',annotation_banner_height=BANNER,
        geometry_or_inference_changed=False,new_inference=False,GT_usage='Offline annotation/display only')
    write(final,dict(complete=not smoke,binding=binding,entries=old['entries'],frames=3 if smoke else n,fps=fps,width=old['width'],height=old['height']+BANNER,
        source_frame_ids=old['source_frame_ids'][:3] if smoke else old['source_frame_ids'],files=files,videos=videos,video_checks=checks,clipped_viewports=old['clipped_viewports'],actual_image_inspection=False,
        visual_approval_automatic=False,seconds=time.time()-start))
    result=dict(case=item['case'],backbone=item['backbone'],complete=not smoke,known_D=ann['annotated'],intervals=ann['intervals_inclusive'],seconds=round(time.time()-start,2))
    print(json.dumps(result),flush=True);return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',required=True);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--smoke-case');args=ap.parse_args();pp=Path(args.plan);plan=read(pp)
    if args.smoke_case:
        item=next(c for c in plan['cases'] if c['backbone']+'/'+c['case']==args.smoke_case);item=dict(item);item['output']=str(pp.parent/'smoke'/args.smoke_case.replace('/','__'));render_case(item,True);return
    sp=pp.parent/'execution_status.json';status=dict(complete=False,pid=os.getpid(),source_sha256=sha(__file__),plan_sha256=sha(pp),CPU_only=True,GPUs_used=[],cases={});write(sp,status)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(render_case,c):c for c in plan['cases']}
        for future in as_completed(jobs):
            c=jobs[future];key=c['backbone']+'/'+c['case']
            try:status['cases'][key]=future.result()
            except Exception as e:status['cases'][key]=dict(complete=False,error=repr(e));print('FAILED',key,repr(e),flush=True)
            write(sp,status)
    status['complete']=len(status['cases'])==len(plan['cases']) and all(c['complete'] for c in status['cases'].values());write(sp,status)
    if not status['complete']:raise SystemExit(1)

if __name__=='__main__':main()
