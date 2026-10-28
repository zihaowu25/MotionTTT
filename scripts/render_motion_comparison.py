"""Render sealed arbitrary N/K predictions as native-camera white meshes on RGB.

Display only: no inference, camera fitting, mesh smoothing or GT-based frame selection.
A shared crop is used only in the comparison grid; individual videos retain full RGB.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from render_motion_demo import Encoder, fit, font, read, sha, write
from render_motion_overlay import Perspective, compose

BG = '#101824'
FG = '#edf3fa'
PALETTE = ['#dce5ee', '#ffcb78', '#77d8ca', '#baa5ff']


def text(im, xy, value, size=22, color=FG):
    ImageDraw.Draw(im).text(xy, str(value), font=font(size), fill=color)


class RGBSource:
    def __init__(self, spec, desc, reference):
        self.info = read(spec['input_json'])
        self.paths = self.info.get('rgb_paths') or desc['bindings'].get('rgb_paths')
        self.n = len(reference['frame_ids'])
        self.display_ids = reference['frame_ids'].copy()
        self.cap = None
        self.meta = {'input_json': spec['input_json'], 'input_json_sha256': sha(spec['input_json'])}
        if desc['dataset'] == 'emdb':
            from motionttt.paths import rebase_dataset_references
            mp = desc['bindings']['input_manifest']
            assert sha(mp['path']) == mp['sha256']
            manifest = rebase_dataset_references(read(mp['path']))
            self.display_ids = np.asarray(manifest['source_frame_ids'])
            assert len(self.display_ids) == self.n
            assert (np.array_equal(reference['frame_ids'], self.display_ids) or
                    np.array_equal(reference['frame_ids'], np.arange(self.n)))
            self.meta['input_manifest'] = mp
        else:
            manifest = None
        if self.paths and len(self.paths) == self.n and all(Path(p).is_file() for p in self.paths):
            self.meta.update(kind='exact_cached_RGB_files', paths=self.paths,
                             file_sha256=[sha(p) for p in self.paths])
        else:
            assert manifest is not None, 'Missing original deployment RGB files'
            video = manifest['video']
            assert sha(video) == manifest['video_sha256']
            self.cap = cv2.VideoCapture(video)
            assert self.cap.isOpened()
            assert int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) == self.n
            self.meta.update(kind='exact_input_carrier_video', video=video, video_sha256=sha(video))
        self.mask = None
        if desc['dataset'] == 'bedlam':
            from motionttt.observations.raster_occlusion import load_mask
            ref = desc['bindings']['deployment_mask']
            assert sha(ref['path']) == ref['sha256']
            self.mask = load_mask(ref['path'])
            assert len(self.mask) == self.n
            self.meta['deployment_mask'] = ref
        self.hash = hashlib.sha256()
        self.position = 0

    def frame(self, t):
        assert t == self.position, 'RGB reads must be consecutive and start at zero'
        self.position += 1
        if self.cap is not None:
            ok, raw = self.cap.read()
            assert ok, ('RGB decode failed', t)
        else:
            raw = cv2.imread(self.paths[t])
            assert raw is not None
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        if self.mask is not None:
            assert self.mask[t].shape == raw.shape[:2]
            raw[self.mask[t]] = 0
        self.hash.update(raw.tobytes())
        return raw

    def close(self):
        if self.cap is not None:
            self.cap.release()


def load_entries(spec):
    result, evidence, reference = {}, [], None
    for entry in spec['entries']:
        path = Path(entry['prediction'])
        receipt = read(path.with_suffix('.json'))
        digest = sha(path)
        assert receipt['complete'] and receipt['prediction_sha256'] == digest
        assert receipt['step'] == entry['K']
        assert not receipt.get('failure') and not receipt.get('fallback_reason')
        metric = read(entry['evaluation'])
        assert metric['status'] == 'ready' and metric['prediction_sha256'] == digest
        assert metric['case'] == spec['case'] and metric['backbone'] == spec['backbone']
        assert metric['step'] == entry['K']
        assert receipt.get('labels_read_online') is False
        with np.load(path, allow_pickle=False) as z:
            data = {k:z[k].copy() for k in ['vertices_world','faces','K','T_camera_from_world','root_world','frame_ids','timestamps']}
        assert np.isfinite(data['vertices_world']).all()
        if reference is None:
            reference = data
        else:
            for key in ['faces','K','T_camera_from_world','root_world','frame_ids','timestamps']:
                assert np.array_equal(data[key], reference[key]), (entry['id'], key)
        result[entry['id']] = data
        evidence.append(dict(entry, prediction_sha256=digest,
                             prediction_receipt_sha256=sha(path.with_suffix('.json')),
                             evaluation_sha256=sha(entry['evaluation']), metrics=metric['metrics'],
                             framewise=metric.get('framewise',{})))
    assert spec['entries'][0]['K'] == 0
    return result, evidence, reference


def shared_crop(data, width, height, enabled):
    if not enabled:
        return [0, 0, width, height]
    boxes = []
    for d in data.values():
        for t in range(len(d['frame_ids'])):
            T, K = d['T_camera_from_world'][t], d['K'][t]
            v = d['vertices_world'][t] @ T[:3,:3].T + T[:3,3]
            p = v @ K.T
            valid = np.isfinite(p).all(axis=1) & (p[:,2] > 1e-4)
            uv = p[valid,:2] / p[valid,2:3]
            if len(uv):
                boxes.append([uv[:,0].min(),uv[:,1].min(),uv[:,0].max(),uv[:,1].max()])
    assert boxes
    q = np.asarray(boxes)
    x0,y0,x1,y1 = q[:,0].min(),q[:,1].min(),q[:,2].max(),q[:,3].max()
    px, py = max(16.,(x1-x0)*.20), max(16.,(y1-y0)*.14)
    return [max(0,math.floor(x0-px)),max(0,math.floor(y0-py)),
            min(width,math.ceil(x1+px)),min(height,math.ceil(y1+py))]


def metric_lines(e, dataset, baseline, t=None):
    m = e['metrics']
    key = 'PVE_H_Full_mm' if dataset == 'bedlam' else 'MVE_mm'
    label = 'Hidden Full PVE' if dataset == 'bedlam' else 'Whole-body MVE'
    value, base = m.get(key), baseline.get(key)
    lines = []
    if value is not None:
        gain = base-value
        lines.append((f'{label}: {value:.3f} mm | gain {gain:+.3f}',
                      '#8de1bd' if gain > 0 else '#ff9fa4' if gain < 0 else '#dce5ee'))
    if dataset == 'bedlam':
        lines.append((f'Clear {m["PVE_Clear_Full_mm"]:.2f} | All {m["PVE_All_Full_mm"]:.2f} mm', '#bbcbdc'))
    else:
        lines.append((f'MPJPE {m["MPJPE_mm"]:.2f} mm | natural hidden-region GT: NA', '#bbcbdc'))
    return lines


def chart(entries, dataset, t, width, height):
    im = Image.new('RGB',(width,height),BG)
    draw = ImageDraw.Draw(im)
    key = 'PVE_H_Full_mm' if dataset == 'bedlam' else 'MVE_mm'
    text(im,(18,18),'Independent GT evaluation',24)
    text(im,(18,55),'Per-frame error (mm); lower is better',19,'#bbcbdc')
    values = [float(v) for e in entries for v in e['framewise'].get(key,[]) if v is not None and math.isfinite(v)]
    if not values:
        text(im,(18,150),'No framewise metric',22);return im
    lo,hi = max(0.,min(values)*.92),max(values)*1.06
    hi = max(hi,lo+1.)
    x0,x1,y0,y1 = 60,width-22,110,height-150
    for level in np.linspace(lo,hi,4):
        y = y1-(level-lo)/(hi-lo)*(y1-y0)
        draw.line((x0,y,x1,y),fill='#2d3b4d',width=1)
        text(im,(8,y-9),f'{level:.0f}',15,'#bbcbdc')
    n = 0
    for j,e in enumerate(entries):
        a = e['framewise'].get(key,[]);n=max(n,len(a));line=[]
        for i,v in enumerate(a):
            if v is not None and math.isfinite(v):
                line.append((x0+i/max(1,len(a)-1)*(x1-x0), y1-(v-lo)/(hi-lo)*(y1-y0)))
            elif line:
                if len(line)>1: draw.line(line,fill=PALETTE[j],width=3)
                line=[]
        if len(line)>1:draw.line(line,fill=PALETTE[j],width=3)
        text(im,(18,height-126+j*27),e['label'],18,PALETTE[j])
    x=x0+t/max(1,n-1)*(x1-x0);draw.line((x,y0,x,y1),fill='#eff5fc',width=2)
    return im


def verify_video(path, frames):
    probe = subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries',
        'stream=width,height,nb_read_frames,r_frame_rate','-of','json',str(path)],check=True,capture_output=True,text=True)
    rec = json.loads(probe.stdout)['streams'][0]
    assert int(rec['nb_read_frames']) == frames
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-threads','1','-i',str(path),'-f','null','-'],
                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    return rec


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--spec',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--renderer',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args();spec=read(a.spec);desc=read(spec['case_json'])
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/'comparison_manifest.json'
    if manifest_path.exists() and not a.smoke:
        old=read(manifest_path)
        assert old['binding']['spec_sha256']==sha(a.spec), 'Different output binding requires new version'
        assert old['binding']['renderer_sha256']==sha(__file__), 'Renderer source changed; use new version'
        assert old['complete'] and all(sha(out/p)==h for p,h in old['files'].items())
        print(json.dumps({'verified_existing':str(out)}),flush=True);return
    data,entries,base=load_entries(spec)
    n=len(base['frame_ids']);dt=np.diff(base['timestamps']);fps=1./float(np.median(dt))
    assert np.allclose(dt,1./fps,rtol=1e-4,atol=1e-6)
    source=RGBSource(spec,desc,base)
    if a.renderer=='cuda':
        from motion_overlay_gpu import Perspective as GPUPerspective
        renderer=GPUPerspective()
    else:renderer=Perspective()
    start=time.time()
    videos=out/'videos';previews=out/'previews';videos.mkdir(exist_ok=True);previews.mkdir(exist_ok=True)
    enc={};comparison=None;files=[];stats={e['id']:[] for e in entries}
    key='PVE_H_Full_mm' if desc['dataset']=='bedlam' else 'MVE_mm'
    prefix=spec['backbone'].upper()+'__'+spec['case']+'__s11'
    names={e['id']:f'videos/{prefix}__{e["id"]}__FULL_RGB_OVERLAY.mp4' for e in entries}
    cmpname=f'videos/{prefix}__COMPARE_INPUT_B0_DEFAULT_BEST__RGB_OVERLAY.mp4'
    columns=2 if len(entries)==3 else 3;tilew=1920//columns;tileh=650;header=104
    imageh=492;gridh=header+2*tileh
    chosen=sorted(set([0,n//4,n//2,3*n//4,n-1]+spec.get('display_frames',[])))
    audit_frames=set(range(0,n,10))|set(chosen)
    audit_tiles=[];crop=None
    for t in range(n):
        raw=source.frame(t);H,W=raw.shape[:2]
        if crop is None:
            crop=shared_crop(data,W,H,desc['dataset']=='emdb')
            assert crop[2]>crop[0] and crop[3]>crop[1]
            scale=1280./max(H,W);iw,ih=max(2,round(W*scale)//2*2),max(2,round(H*scale)//2*2)
            resize=np.diag([iw/W,ih/H,1.])
            if not a.smoke:
                for e in entries:
                    path=out/names[e['id']]
                    enc[e['id']]=Encoder(path,iw,ih+150,fps,path.with_suffix('.encode.log'));files.append(path)
                path=out/cmpname
                comparison=Encoder(path,1920,gridh,fps,path.with_suffix('.encode.log'));files.append(path)
        frame=cv2.resize(raw,(iw,ih),interpolation=cv2.INTER_AREA if iw<W else cv2.INTER_LINEAR)
        x0,y0,x1,y1=crop
        box=[round(x0*iw/W),round(y0*ih/H),round(x1*iw/W),round(y1*ih/H)]
        grid=Image.new('RGB',(1920,gridh),BG)
        text(grid,(18,9),f'{spec["backbone"].upper()} | {spec["scene"]} | {spec["case"]}',28)
        text(grid,(18,47),f'Source frame {int(source.display_ids[t])} | {t/fps:.2f}s | {spec["role"]} | seed11 final1024',20,'#becfdf')
        text(grid,(18,77),'Native camera + frozen root | same RGB / shared display crop | white x-ray mesh (no scene-depth masking)',17,'#becfdf')
        original=Image.new('RGB',(tilew,tileh),BG)
        text(original,(14,9),'DEPLOYMENT INPUT RGB',24)
        cropframe=frame[box[1]:box[3],box[0]:box[2]]
        original.paste(fit(cropframe,(tilew,imageh),bg=(16,24,36)),(0,51))
        note='Actual RGB masking D retained; synthetic BEDLAM video' if desc['dataset']=='bedlam' else 'EMDB real video | known-camera 120-frame chunk'
        text(original,(14,554),note,17,'#becfdf')
        text(original,(14,587),'Numbers: clip means; gain > 0 means improvement',18,'#becfdf')
        if desc['dataset']=='emdb':text(original,(14,617),'Shared crop for visibility; individual overlays keep full RGB',16,'#becfdf')
        grid.paste(original,(0,header))
        for j,e in enumerate(entries,1):
            d=data[e['id']];T=d['T_camera_from_world'][t]
            v=d['vertices_world'][t]@T[:3,:3].T+T[:3,3]
            mesh,mask=renderer.render(v,d['faces'],resize@d['K'][t],iw,ih)
            overlay=compose(frame,mesh,mask,.68)
            stats[e['id']].append({'frame':t,'pixels':int((mask>0).sum()),
                'image_pixels':int(mask.size),'touches_boundary':bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())})
            tile=Image.new('RGB',(tilew,tileh),BG)
            text(tile,(14,9),e['label'],24,PALETTE[j-1])
            tile.paste(fit(overlay[box[1]:box[3],box[0]:box[2]],(tilew,imageh),bg=(16,24,36)),(0,51))
            for li,(line,col) in enumerate(metric_lines(e,desc['dataset'],entries[0]['metrics'])):
                text(tile,(14,554+31*li),line,18,col)
            text(tile,(14,617),'Same camera/root; no per-method fit or geometry edits',16,'#becfdf')
            grid.paste(tile,((j%columns)*tilew,header+(j//columns)*tileh))
            if not a.smoke:
                single=Image.new('RGB',(iw,ih+150),BG)
                labelsize=max(13,min(26,iw//35))
                text(single,(12,8),f'{spec["backbone"].upper()} | {e["label"]}',labelsize,PALETTE[j-1])
                text(single,(12,43),f'{spec["case"]} | source frame {int(source.display_ids[t])}',max(12,min(20,iw//36)))
                single.paste(Image.fromarray(overlay),(0,76))
                for li,(line,col) in enumerate(metric_lines(e,desc['dataset'],entries[0]['metrics'])):
                    text(single,(12,ih+83+li*26),line,max(11,min(18,iw//42)),col)
                enc[e['id']].push(single)
        if len(entries)==4:
            grid.paste(chart(entries,desc['dataset'],t,tilew,tileh),(2*tilew,header+tileh))
        if t in chosen:
            path=previews/f'frame_{t:03d}__source_{int(source.display_ids[t]):06d}.jpg';grid.save(path,quality=94);files.append(path)
        if t in audit_frames:
            thumb=grid.resize((960,702),Image.Resampling.LANCZOS);audit_tiles.append((t,thumb))
        if a.smoke:
            path=out/'smoke.jpg';grid.save(path,quality=96);source.close();print(json.dumps({'smoke':str(path),'crop':crop,'seconds':time.time()-start}));return
        comparison.push(grid)
        if t%30==0:print(json.dumps({'case':spec['case'],'backbone':spec['backbone'],'frame':t,'total':n}),flush=True)
    source.close()
    for encoder in enc.values():encoder.close()
    comparison.close()
    checks={str(p.relative_to(out)):verify_video(p,n) for p in files if p.suffix=='.mp4'}
    for page in range(0,len(audit_tiles),4):
        group=audit_tiles[page:page+4];contact=Image.new('RGB',(1920,1404),BG)
        for i,(_,thumb) in enumerate(group):contact.paste(thumb,((i%2)*960,(i//2)*702))
        path=previews/f'temporal_review_{page//4:02d}.jpg';contact.save(path,quality=92);files.append(path)
    frozen={k:hashlib.sha256(np.ascontiguousarray(base[k]).tobytes()).hexdigest() for k in ['faces','root_world','K','T_camera_from_world','frame_ids','timestamps']}
    bind=dict(schema='native_RGB_comparison_v1',spec=spec,spec_sha256=sha(a.spec),case_sha256=sha(spec['case_json']),
              renderer_sha256=sha(__file__),renderer=a.renderer,render_backend_sha256=sha(ROOT/'scripts'/('motion_overlay_gpu.py' if a.renderer=='cuda' else 'motion_overlay_raster.cpp')),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),source=source.meta,source_pixel_stream_sha256=source.hash.hexdigest(),
              same_root_camera_geometry=frozen,shared_display_crop=crop,individual_full_RGB=True,
              scene_depth_occlusion=False,xray_overlay=True,alpha=.68,pose_edits=False,smoothing=False,
              method_specific_alignment=False,reused_sealed_predictions=True,model_forward_executed=False)
    write(out/'comparison_manifest.json',dict(complete=True,binding=bind,entries=entries,frames=n,fps=fps,width=1920,height=gridh,
          native_frame_ids=base['frame_ids'].tolist(),source_frame_ids=source.display_ids.tolist(),
          videos=dict(comparison=cmpname,overlays=names),files={str(p.relative_to(out)):sha(p) for p in files},
          video_checks=checks,mask_statistics=stats,seconds=time.time()-start,
          visual_review=dict(actual_inspection=False,decoded_all_frames=True,contact_local_frames=sorted(audit_frames))))
    print(json.dumps({'complete':True,'case':spec['case'],'backbone':spec['backbone'],'seconds':time.time()-start}),flush=True)

if __name__=='__main__':main()
