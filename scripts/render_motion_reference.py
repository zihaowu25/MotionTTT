"""Display sealed motion predictions on original RGB with actual D outlines.

Unmasked reference pixels are used only by this renderer, after inference has
finished. The independently reconstructed black deployment RGB stream must
match the previous masked-demo seal exactly. Natural occluders are preserved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from render_motion_comparison import RGBSource,load_entries,shared_crop,metric_lines,chart,verify_video,BG,PALETTE,text
from render_motion_demo import Encoder,fit,font,read,sha,write
from render_motion_overlay import compose


class ReferenceSource(RGBSource):
    def __init__(self,*args):
        super().__init__(*args)
        self.deployment_hash=hashlib.sha256()
        self.last_deployment=None
        self.changed_reference_pixels=0
        self.changed_outside_D=0

    def frame(self,t):
        mask=self.mask
        self.mask=None
        try: raw=super().frame(t)
        finally:self.mask=mask
        deployed=raw.copy()
        if mask is not None:
            assert mask[t].shape==raw.shape[:2]
            deployed[mask[t]]=0
            difference=np.any(raw!=deployed,axis=-1)
            self.changed_reference_pixels+=int(difference.sum())
            self.changed_outside_D+=int((difference & ~mask[t]).sum())
        self.deployment_hash.update(deployed.tobytes())
        self.last_deployment=deployed
        return raw


def dashed_outline(rgb,mask):
    out=rgb.copy()
    if mask is None or not np.any(mask):return out
    contours,_=cv2.findContours(np.asarray(mask,dtype=np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        points=contour[:,0,:].astype(float)
        if len(points)<2:continue
        points=np.vstack([points,points[0]])
        phase=0.
        for a,b in zip(points[:-1],points[1:]):
            delta=b-a;length=float(np.linalg.norm(delta))
            if length<=1e-9:continue
            offset=0.
            while offset<length-1e-9:
                cycle=(phase+offset)%16.
                span=min(length-offset,(10.-cycle) if cycle<10. else (16.-cycle))
                if cycle<10. and span>1e-8:
                    start=np.rint(a+delta*(offset/length)).astype(int)
                    stop=np.rint(a+delta*((offset+span)/length)).astype(int)
                    cv2.line(out,tuple(start),tuple(stop),(12,20,30),5,cv2.LINE_AA)
                    cv2.line(out,tuple(start),tuple(stop),(255,216,45),3,cv2.LINE_AA)
                offset+=max(span,1e-7)
            phase=(phase+length)%16.
    return out


def detail_roi(source,main_crop,width,height):
    if source.mask is None:return list(main_crop),'shared_person_crop_no_natural_visibility_GT'
    union=np.any(source.mask,axis=0)
    yy,xx=np.where(union)
    assert len(xx),'No erased deployment region to outline'
    x0,x1,y0,y1=int(xx.min()),int(xx.max())+1,int(yy.min()),int(yy.max())+1
    px,py=max(8,int((x1-x0)*.28)),max(8,int((y1-y0)*.20))
    return [max(0,x0-px),max(0,y0-py),min(width,x1+px),min(height,y1+py)],'fixed_union_of_actual_D_over_time_plus_padding'


def fitted_crop(frame,box,width,height):
    x0,y0,x1,y1=box
    assert x1>x0 and y1>y0
    return fit(frame[y0:y1,x0:x1],(width,height),bg=(16,24,36))


def grid_image(spec,desc,entries,reference,overlays,deployment,box,t,fps,source_id,active,detail=False):
    columns=2 if len(entries)==3 else 3;tw=1920//columns;th=650;header=104;imageh=492
    grid=Image.new('RGB',(1920,header+2*th),BG)
    text(grid,(18,9),f'{spec["backbone"].upper()} | {spec["scene"]} | '+('REGION DETAIL' if detail else 'REFERENCE OVERLAY'),27)
    text(grid,(18,47),f'{spec["case"]} | source frame {source_id} | {t/fps:.2f}s | '+('D ACTIVE: hidden from model' if active else 'D inactive' if desc['dataset']=='bedlam' else 'Natural input: no artificial D'),20,'#becfdf')
    text(grid,(18,77),('Reference RGB: visualization only | yellow dashed outline = actual hidden D | identical sealed predictions / camera / root' if desc['dataset']=='bedlam' else 'Original real RGB | natural scene occluders retained | no reconstructed hidden pixels / artificial D outline'),17,'#ffe292')
    original=Image.new('RGB',(tw,th),BG)
    text(original,(14,9),'UNMASKED RGB REFERENCE' if desc['dataset']=='bedlam' else 'ORIGINAL REAL RGB',24)
    original.paste(fitted_crop(reference,box,tw,imageh),(0,51))
    if desc['dataset']=='bedlam' and not detail:
        thumbw=min(144,tw//5);thumbh=180
        thumb=fit(deployment,(thumbw,thumbh),bg=(16,24,36))
        x=tw-thumbw-10;y=75
        original.paste(thumb,(x,y))
        ImageDraw.Draw(original).rectangle((x,y,x+thumbw-1,y+thumbh-1),outline='#93a7bb',width=1)
        text(original,(x,y+thumbh+5),'ACTUAL INPUT',11,'#d4e0ed')
        text(original,(x,y+thumbh+23),'black D retained',10,'#d4e0ed')
    note='Original pixels inside D shown ONLY for visual comparison' if desc['dataset']=='bedlam' else 'Natural scene occluders remain in the original video'
    text(original,(14,554),note,17,'#ffe292')
    text(original,(14,587),'Numbers: clip means | gain > 0 = lower error',18,'#becfdf')
    text(original,(14,617),'Fixed shared D-region crop' if detail and desc['dataset']=='bedlam' else 'No inferred reference pixels or method-specific alignment',16,'#becfdf')
    grid.paste(original,(0,header))
    for j,e in enumerate(entries,1):
        tile=Image.new('RGB',(tw,th),BG)
        text(tile,(14,9),e['label'],24,PALETTE[j-1])
        tile.paste(fitted_crop(overlays[e['id']],box,tw,imageh),(0,51))
        for li,(line,col) in enumerate(metric_lines(e,desc['dataset'],entries[0]['metrics'])):text(tile,(14,554+31*li),line,18,col)
        text(tile,(14,617),'Reference display only | white mesh from masked input' if desc['dataset']=='bedlam' else 'Same real input | natural scene occluders retained',16,'#becfdf')
        grid.paste(tile,((j%columns)*tw,header+(j//columns)*th))
    if len(entries)==4:grid.paste(chart(entries,desc['dataset'],t,tw,th),(2*tw,header+th))
    return grid


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--spec',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--renderer',choices=['cpu','cuda'],default='cpu');ap.add_argument('--smoke',action='store_true');ap.add_argument('--smoke-frame',type=int)
    a=ap.parse_args();spec=read(a.spec);desc=read(spec['case_json'])
    assert sha(spec['case_json'])==spec['case_sha256']
    prior_path=Path(spec['prior_comparison_manifest']);assert sha(prior_path)==spec['prior_comparison_manifest_sha256'];prior=read(prior_path)
    for e in spec['entries']:
        assert sha(e['prediction'])==e['prediction_sha256'] and sha(e['evaluation'])==e['evaluation_sha256']
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    manifest=out/'comparison_manifest.json'
    if manifest.exists() and not a.smoke:
        previous=read(manifest)
        assert previous['binding']['spec_sha256']==sha(a.spec) and previous['binding']['renderer_sha256']==sha(__file__)
        assert previous['complete'] and all(sha(out/p)==digest for p,digest in previous['files'].items())
        print('VERIFIED_EXISTING',out,flush=True);return
    data,entries,base=load_entries(spec)
    for e,old in zip(entries,prior['entries']):
        assert e['id']==old['id'] and e['prediction_sha256']==old['prediction_sha256'] and e['evaluation_sha256']==old['evaluation_sha256']
    n=len(base['frame_ids']);dt=np.diff(base['timestamps']);fps=1./float(np.median(dt));assert np.allclose(dt,1./fps,rtol=1e-4,atol=1e-6)
    source=ReferenceSource(spec,desc,base)
    detail_enabled=source.mask is not None
    if a.renderer=='cuda':
        from motion_overlay_gpu import Perspective
    else:
        from render_motion_overlay import Perspective
    renderer=Perspective()
    videos=out/'videos';previews=out/'previews';videos.mkdir(exist_ok=True);previews.mkdir(exist_ok=True)
    prefix=spec['backbone'].upper()+'__'+spec['case']+'__s11'
    suffix='UNMASKED_REFERENCE_OVERLAY' if detail_enabled else 'ORIGINAL_RGB_OVERLAY'
    names={e['id']:f'videos/{prefix}__{e["id"]}__{suffix}.mp4' for e in entries}
    compare_name=f'videos/{prefix}__COMPARE__REFERENCE_DASHED_D.mp4'
    detail_name=f'videos/{prefix}__DETAIL_COMPARE__REFERENCE_DASHED_D.mp4'
    started=time.time();enc={};main_encoder=None;detail_encoder=None;files=[];stats={e['id']:[] for e in entries}
    active_frames=[] if source.mask is None else np.flatnonzero(source.mask.reshape(n,-1).any(axis=1)).tolist()
    chosen=sorted(set([0,n//4,n//2,3*n//4,n-1]+spec.get('display_frames',[])+([active_frames[len(active_frames)//2]] if active_frames else [])))
    smoke_t=a.smoke_frame if a.smoke_frame is not None else (active_frames[len(active_frames)//2] if active_frames else n//2)
    audit_frames=sorted(set(range(0,n,10))|set(chosen));audit_main=[];audit_detail=[];crop=None
    for t in range(n):
        raw=source.frame(t);H,W=raw.shape[:2]
        if crop is None:
            crop=shared_crop(data,W,H,desc['dataset']=='emdb');roi,roi_kind=detail_roi(source,crop,W,H)
            scale=1280./max(H,W);iw,ih=max(2,round(W*scale)//2*2),max(2,round(H*scale)//2*2);resize=np.diag([iw/W,ih/H,1.])
            scaled=lambda b:[round(b[0]*iw/W),round(b[1]*ih/H),round(b[2]*iw/W),round(b[3]*ih/H)]
            box=scaled(crop);detail_box=scaled(roi)
            if not a.smoke:
                for e in entries:
                    p=out/names[e['id']];enc[e['id']]=Encoder(p,iw,ih+190,fps,p.with_suffix('.encode.log'));files.append(p)
                for name,kind in ([(compare_name,'main'),(detail_name,'detail')] if detail_enabled else [(compare_name,'main')]):
                    p=out/name;encoder=Encoder(p,1920,1404,fps,p.with_suffix('.encode.log'));files.append(p)
                    if kind=='main':main_encoder=encoder
                    else:detail_encoder=encoder
        if a.smoke and t!=smoke_t:continue
        frame=cv2.resize(raw,(iw,ih),interpolation=cv2.INTER_AREA if iw<W else cv2.INTER_LINEAR)
        deployment=cv2.resize(source.last_deployment,(iw,ih),interpolation=cv2.INTER_AREA if iw<W else cv2.INTER_LINEAR)
        D=None if source.mask is None else cv2.resize(source.mask[t].astype(np.uint8),(iw,ih),interpolation=cv2.INTER_NEAREST)>0
        ref=dashed_outline(frame,D);overlays={}
        for e in entries:
            d=data[e['id']];T=d['T_camera_from_world'][t];v=d['vertices_world'][t]@T[:3,:3].T+T[:3,3]
            mesh,mask=renderer.render(v,d['faces'],resize@d['K'][t],iw,ih)
            overlays[e['id']]=dashed_outline(compose(frame,mesh,mask,.55),D)
            stats[e['id']].append({'frame':t,'pixels':int((mask>0).sum()),'touches_boundary':bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())})
        active=bool(D is not None and D.any());sid=int(source.display_ids[t])
        main=grid_image(spec,desc,entries,ref,overlays,deployment,box,t,fps,sid,active)
        detail=grid_image(spec,desc,entries,ref,overlays,deployment,detail_box,t,fps,sid,active,True) if detail_enabled else None
        if a.smoke:
            main.save(out/'smoke_main.jpg',quality=96)
            if detail is not None:detail.save(out/'smoke_detail.jpg',quality=96)
            source.close();print(json.dumps({'smoke':True,'frame':t,'detail_roi':roi}));return
        for e in entries:
            single=Image.new('RGB',(iw,ih+190),BG);fs=max(13,min(24,iw//35))
            text(single,(12,8),spec['backbone'].upper()+' | '+e['label'],fs)
            text(single,(12,43),'Unmasked reference: visualization only' if detail_enabled else 'Original RGB; natural occluders retained',max(11,min(18,iw//38)),'#ffe292')
            text(single,(12,68),f'Source frame {sid} | '+('yellow dashes = hidden D' if detail_enabled else 'natural visibility GT: NA'),max(10,min(17,iw//40)),'#becfdf')
            single.paste(Image.fromarray(overlays[e['id']]),(0,99))
            for li,(line,col) in enumerate(metric_lines(e,desc['dataset'],entries[0]['metrics'])):text(single,(12,ih+108+li*26),line,max(10,min(18,iw//42)),col)
            enc[e['id']].push(single)
        main_encoder.push(main)
        if detail_encoder is not None:detail_encoder.push(detail)
        if t in chosen:
            for kind,im in ([('main',main),('detail',detail)] if detail_enabled else [('main',main)]):
                p=previews/f'frame_{t:03d}__source_{sid:06d}__{kind}.jpg';im.save(p,quality=94);files.append(p)
        if t in audit_frames:
            audit_main.append(main.resize((960,702),Image.Resampling.LANCZOS))
            if detail is not None:audit_detail.append(detail.resize((960,702),Image.Resampling.LANCZOS))
        if t%30==0:print(json.dumps({'case':spec['case'],'backbone':spec['backbone'],'frame':t,'total':n}),flush=True)
    source.close()
    assert source.changed_outside_D==0
    assert source.deployment_hash.hexdigest()==prior['binding']['source_pixel_stream_sha256'],'Actual model-input RGB seal differs from previous demos'
    if source.mask is None:assert source.hash.hexdigest()==source.deployment_hash.hexdigest()
    for e in enc.values():e.close()
    main_encoder.close()
    if detail_encoder is not None:detail_encoder.close()
    checks={str(p.relative_to(out)):verify_video(p,n) for p in files if p.suffix=='.mp4'}
    for kind,tiles in [('main',audit_main),('detail',audit_detail)]:
        for page in range(0,len(tiles),4):
            contact=Image.new('RGB',(1920,1404),BG)
            for j,im in enumerate(tiles[page:page+4]):contact.paste(im,((j%2)*960,(j//2)*702))
            p=previews/f'temporal_review_{kind}_{page//4:02d}.jpg';contact.save(p,quality=92);files.append(p)
    binding=dict(schema='reference_RGB_dashed_actual_D_v1',spec=spec,spec_sha256=sha(a.spec),case_sha256=sha(spec['case_json']),renderer_sha256=sha(__file__),
        helper_sha256=sha(ROOT/'scripts/render_motion_comparison.py'),renderer=a.renderer,render_backend_sha256=sha(ROOT/'scripts'/('motion_overlay_gpu.py' if a.renderer=='cuda' else 'motion_overlay_raster.cpp')),
        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),source=source.meta,prior_comparison_manifest_sha256=sha(prior_path),
        source_pixel_stream_sha256=source.deployment_hash.hexdigest(),actual_model_input_stream_sha256=source.deployment_hash.hexdigest(),
        reference_RGB_stream_sha256=source.hash.hexdigest(),reference_changed_pixels=source.changed_reference_pixels,reference_changed_outside_D=0,
        display_mode='unmasked_reference_dashed_D',visualization_only=True,inference_input_unchanged=True,natural_hidden_pixels_reconstructed=False,
        dashed_outline='sealed actual D pixel-mask boundary; yellow; only when D active',shared_display_crop=crop,detail_crop=roi if detail_enabled else None,detail_crop_source=roi_kind if detail_enabled else 'not_exported_no_artificial_D',
        input_thumbnail='actual masked deployment RGB in main reference panel; artificial D cases only',alpha=.55,scene_depth_occlusion=False,xray_overlay=True,
        root_camera_unchanged=True,method_specific_alignment=False,pose_edits=False,smoothing=False,reused_sealed_predictions=True,model_forward_executed=False)
    write(manifest,dict(complete=True,binding=binding,entries=entries,frames=n,fps=fps,width=1920,height=1404,
        native_frame_ids=base['frame_ids'].tolist(),source_frame_ids=source.display_ids.tolist(),D_active_local_frames=active_frames,
        videos=dict(comparison=compare_name,detail_comparison=detail_name if detail_enabled else None,overlays=names),files={str(p.relative_to(out)):sha(p) for p in files},video_checks=checks,
        mask_statistics=stats,seconds=time.time()-started,visual_review=dict(actual_inspection=False,decoded_all_frames=True,contact_local_frames=audit_frames)))
    print(json.dumps({'complete':True,'case':spec['case'],'backbone':spec['backbone'],'seconds':time.time()-started}),flush=True)

if __name__=='__main__':main()
