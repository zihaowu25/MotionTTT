"""Metric-space GT/prediction overlays from sealed meshes; no inference or fitting.

Each viewport contains a white prediction and a cyan GT ghost/wireframe. All
methods/times use one orthographic scale and three fixed first-camera-relative
views. GT is used only by this offline display/export process.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from render_motion_comparison import load_entries, verify_video
from render_motion_demo import Encoder, font, read, sha, write
from ttt_horizon_evaluate import load_bound, sparse_geometry

BG = (23, 32, 45)
CYAN = np.array([45, 222, 224], dtype=np.float32)
ANGLES = [0, 45, 90]
VIEW_NAMES = ['Reference view (0 deg)', 'Oblique view (+45 deg)', 'Side view (+90 deg)']


def text(im, xy, s, size=22, color='#edf3fa'):
    ImageDraw.Draw(im).text(xy, str(s), font=font(size), fill=color)


def geometry(spec, desc, data, entries):
    """Use exactly the positional metric's topology and pelvis convention."""
    labels = desc['bindings']['labels']
    full = load_bound(labels['full'])
    base = data[entries[0]['id']]
    n = len(base['frame_ids'])
    checks, assets = {}, {}
    if desc['dataset'] == 'bedlam':
        sparse = load_bound(labels['sparse'])
        assert np.array_equal(full['frame_ids'], base['frame_ids'])
        assert np.array_equal(sparse['frame_ids'], base['frame_ids'])
        gt = full['vertices_world'] - sparse['root_world'][:, None]
        pred = {}
        for e in entries:
            d = data[e['id']]
            root = d['root_world'] if spec['backbone'] == 'duomo' else sparse_geometry(d['vertices_world'], 'cuda:0')[1]
            pred[e['id']] = d['vertices_world'] - root[:, None]
        ids = full['frame_ids']
        convention = 'BEDLAM: full SMPL-X10475; GT sparse-label root; DuoMo frozen root / GENMO mesh-regressed root'
        key = 'PVE_All_Full_mm'
    else:
        import joblib
        ids = full['source_frame_ids']
        assert np.array_equal(base['frame_ids'], ids) or np.array_equal(base['frame_ids'], np.arange(n))
        assert np.allclose(base['timestamps']-base['timestamps'][0], full['timestamps']-full['timestamps'][0], atol=1e-8, rtol=0)
        mapfile = ROOT/'assets/body_models/conversion/smplx2smpl.pkl'
        regfile = ROOT.parent/'open-source/GEM/gem/utils/body_model/smpl_neutral_J_regressor.pt'
        matrix = torch.as_tensor(np.asarray(joblib.load(mapfile)['matrix'], np.float32).squeeze(), device='cuda:0')
        reg = torch.load(regfile, map_location='cpu', weights_only=True).numpy()
        gtroot = (full['joints_world'][:, 1] + full['joints_world'][:, 2])*.5
        gt = full['vertices_world'] - gtroot[:, None]
        pred = {}
        for e in entries:
            v = torch.as_tensor(data[e['id']]['vertices_world'], device='cuda:0')
            v = (matrix @ v.permute(1,0,2).reshape(10475,-1)).reshape(6890,n,3).permute(1,0,2).cpu().numpy()
            j = np.einsum('jv,tvc->tjc', reg, v, optimize=True)
            pred[e['id']] = v - ((j[:,1]+j[:,2])*.5)[:,None]
        assets = dict(mapping_sha256=sha(mapfile), regressor_sha256=sha(regfile))
        convention = 'EMDB: map prediction SMPL-X10475 to SMPL6890; independently subtract hip1/hip2 midpoint, as non-PA MVE'
        key = 'MVE_mm'
    faces = np.asarray(full['faces'], np.int64)
    assert faces.min() >= 0 and faces.max() < gt.shape[1]
    for e in entries:
        p = pred[e['id']]
        assert p.shape == gt.shape and np.isfinite(p).all() and np.isfinite(gt).all()
        err = np.linalg.norm(p-gt, axis=-1).mean(1)*1000
        fw = e['framewise'][key]
        valid = np.asarray([v is not None and math.isfinite(v) for v in fw])
        diff = float(np.max(np.abs(err[valid]-np.asarray([0 if v is None else v for v in fw])[valid])))
        assert diff < .005, ('Display/metric root or topology mismatch',e['id'],diff)
        checks[e['id']] = dict(metric=key, max_framewise_difference_mm=diff)
    return gt, pred, faces, ids, dict(label_bindings=labels, coordinate_convention=convention,
        metric_reproduction=checks, **assets)


class OrthographicBatch:
    def __init__(self, faces, width, height, ymag):
        from pytorch3d.structures import Meshes
        from pytorch3d.renderer.mesh import rasterize_meshes
        from pytorch3d.ops import interpolate_face_attributes
        self.Meshes, self.rasterize, self.interpolate = Meshes, rasterize_meshes, interpolate_face_attributes
        self.faces = torch.as_tensor(faces, device='cuda:0', dtype=torch.long)
        self.w, self.h, self.ymag = width, height, ymag
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    @torch.no_grad()
    def render(self, vertices):
        v = torch.as_tensor(np.asarray(vertices,np.float32), device='cuda:0')
        count, nv, _ = v.shape
        f = self.faces
        tri = v[:, f]
        fn = torch.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0],dim=-1)
        normals = torch.zeros_like(v)
        for j in range(3):
            normals.index_add_(1,f[:,j],fn)
        normals = torch.nn.functional.normalize(normals,dim=-1,eps=1e-12)
        ndc = v.clone()
        factor = self.h/(self.ymag*min(self.w,self.h))
        ndc[...,0] *= -factor
        ndc[...,1] *= -factor
        ndc[...,2] += 8.
        mesh = self.Meshes(verts=list(ndc.unbind()), faces=[f]*count)
        pix, _, bary, _ = self.rasterize(mesh,image_size=(self.h,self.w),faces_per_pixel=1,
            blur_radius=0.,bin_size=None,max_faces_per_bin=max(10000,len(f)),
            perspective_correct=False,cull_backfaces=False,cull_to_frustum=False)
        interp = self.interpolate(pix,bary,normals[:,f].reshape(-1,3,3))[:,:,:,0]
        n = torch.nn.functional.normalize(interp,dim=-1,eps=1e-12)
        n = torch.where(n[...,2:3]>0,-n,n)
        key = torch.tensor([-.35,-.55,-1.],device=v.device); key /= key.norm()
        fill = torch.tensor([.7,.15,-.5],device=v.device); fill /= fill.norm()
        light = .38+.48*(n*key).sum(-1).clamp_min(0)+.15*(n*fill).sum(-1).clamp_min(0)
        spec = .08*(-n[...,2]).clamp_min(0).pow(25)
        albedo = torch.tensor([.90,.91,.93],device=v.device)
        rgb = ((albedo*light[...,None]+spec[...,None]).clamp(0,1).pow(1/2.2)*255).round().byte()
        mask = pix[:,:,:,0] >= 0
        wire = (bary[:,:,:,0].min(-1).values < .008) & mask
        return rgb.cpu().numpy(), mask.cpu().numpy(), wire.cpu().numpy()


def overlay(rgb, mask, gtmask, gtwire):
    out = np.full_like(rgb,BG,dtype=np.uint8).astype(np.float32)
    out[mask] = rgb[mask]
    # GT is independently visible as a ghost (X-ray) even behind prediction.
    out[gtmask] = out[gtmask]*.80 + CYAN*.20
    out[gtwire] = out[gtwire]*.64 + CYAN*.36
    boundary = cv2.morphologyEx(gtmask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)) > 0
    out[boundary] = CYAN*.92 + out[boundary]*.08
    return Image.fromarray(np.clip(out,0,255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--spec',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--renderer',choices=['cuda'],default='cuda'); ap.add_argument('--smoke',action='store_true')
    args = ap.parse_args(); spec = read(args.spec); desc = read(spec['case_json'])
    assert sha(spec['case_json']) == spec['case_sha256']
    out = Path(args.output); out.mkdir(parents=True,exist_ok=True)
    mp = out/'comparison_manifest.json'
    if mp.exists():
        old = read(mp)
        assert old['complete'] and old['binding']['renderer_sha256']==sha(__file__)
        assert old['binding']['spec_sha256']==sha(args.spec)
        assert all(sha(out/p)==h for p,h in old['files'].items())
        print('VERIFIED_EXISTING',out,flush=True); return
    data, entries, base = load_entries(spec)
    gt, pred, faces, ids, label_audit = geometry(spec,desc,data,entries)
    n = len(gt); dt = np.diff(base['timestamps']); fps = 1/float(np.median(dt))
    assert np.allclose(dt,1/fps,atol=1e-6,rtol=1e-4)
    # One first-camera orientation, then fixed yaw; no temporal or per-method fit.
    rot0 = base['T_camera_from_world'][0,:3,:3].T
    rotations = []
    for degrees in ANGLES:
        a = math.radians(degrees); c,s = math.cos(a),math.sin(a)
        rotations.append(rot0 @ np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float32))
    centered, gtviews, centers = [], [], []
    for rotation in rotations:
        gv = gt@rotation; pv = {e['id']:pred[e['id']]@rotation for e in entries}
        union = [gv.reshape(-1,3)] + [v.reshape(-1,3) for v in pv.values()]
        lo = np.minimum.reduce([v.min(0) for v in union]); hi = np.maximum.reduce([v.max(0) for v in union])
        center = (lo+hi)*.5
        centers.append(center); gtviews.append(gv-center)
        centered.append({k:v-center for k,v in pv.items()})
    width,height = 1920,1680; cols = len(entries); cellw,cellh = width//cols,464
    # One metric scale for ALL three views, methods and times.
    maxy = max(float(np.abs(v[:,:,:2][:,:,1]).max()) for v in gtviews)
    maxx = max(float(np.abs(v[:,:,0]).max()) for v in gtviews)
    for pv in centered:
        for v in pv.values():
            maxy = max(maxy,float(np.abs(v[:,:,1]).max()))
            maxx = max(maxx,float(np.abs(v[:,:,0]).max()))
    ymag = max(maxy,maxx*cellh/cellw)*1.09
    renderer = OrthographicBatch(faces,cellw,cellh,ymag)
    videos,previews = out/'videos',out/'previews'; videos.mkdir(exist_ok=True);previews.mkdir(exist_ok=True)
    prefix = spec['backbone'].upper()+'__'+spec['case']+'__s11'
    cmpname = 'videos/'+prefix+'__COMPARE_GT_OVERLAY__VIEWS_000_045_090.mp4'
    names = {e['id']:'videos/'+prefix+'__'+e['id']+'__GT_OVERLAY__VIEWS_000_045_090.mp4' for e in entries}
    cm = Encoder(out/cmpname,width,height,fps,(out/cmpname).with_suffix('.encode.log'))
    singles = {e['id']:Encoder(out/names[e['id']],1440,800,fps,(out/names[e['id']]).with_suffix('.encode.log')) for e in entries}
    selected = set([0,n-1,n//2]+spec.get('display_frames',[])); output_frames = [int(ids[t]) for t in range(n)]
    key = 'PVE_H_Full_mm' if desc['dataset']=='bedlam' else 'MVE_mm'
    baseline = entries[0]['metrics'][key]; start = time.time(); clipped = 0
    frame_range = range(3) if args.smoke else range(n)
    for t in frame_range:
        batches = []
        for vi in range(3):
            batches.append(gtviews[vi][t]); batches.extend(centered[vi][e['id']][t] for e in entries)
        colors,masks,wires = renderer.render(np.stack(batches))
        cells = {}
        for vi in range(3):
            offset = vi*(cols+1); gm,gw = masks[offset],wires[offset]
            for j,e in enumerate(entries):
                q = offset+j+1
                cells[vi,e['id']] = overlay(colors[q],masks[q],gm,gw)
                m = masks[q]|gm
                clipped += int(m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any())
        page = Image.new('RGB',(width,height),BG)
        text(page,(24,10),spec['backbone'].upper()+' | '+spec['scene'],29)
        text(page,(24,49),'WHITE: prediction mesh   |   CYAN: paired 3D GT ghost + wireframe (X-ray overlay)',24)
        text(page,(24,84),f'Frame {int(ids[t])} | {t/fps:.2f}s | Same metric scale; pelvis translation removed; no rotation/scale alignment',20,'#bdcbdc')
        for j,e in enumerate(entries):
            x = j*cellw
            text(page,(x+14,118),e['label'],23)
            for vi in range(3):
                y = 156+vi*492; page.paste(cells[vi,e['id']],(x,y))
                text(page,(x+12,y+6),VIEW_NAMES[vi],20,'#ffce80')
            val = e['metrics'][key]; gain = baseline-val
            text(page,(x+14,1634),f'{"Hidden PVE" if desc["dataset"]=="bedlam" else "Whole MVE"}: {val:.2f} mm | gain {gain:+.2f}',20)
            single = Image.new('RGB',(1440,800),BG)
            text(single,(22,12),spec['backbone'].upper()+' | '+spec['case']+' | '+e['label'],28)
            text(single,(22,55),'White prediction + cyan GT in EVERY view | root-centered; no rotation/scale fitting',22)
            for vi in range(3):
                im = cells[vi,e['id']]; neww = round(im.width*620/im.height)
                im = im.resize((neww,620),Image.Resampling.LANCZOS)
                # Shared portrait camera; paste without changing aspect.
                if neww>480:
                    im = cells[vi,e['id']].resize((480,round(480*cellh/cellw)),Image.Resampling.LANCZOS)
                single.paste(im,(vi*480+(480-im.width)//2,122+(620-im.height)//2))
                text(single,(vi*480+16,94),VIEW_NAMES[vi],22,'#ffce80')
            text(single,(22,760),f'Frame {int(ids[t])} | {t/fps:.2f}s | clip mean: {val:.3f} mm | gain vs frozen {gain:+.3f} mm',23)
            singles[e['id']].push(single)
        cm.push(page)
        if t in selected or args.smoke:
            page.save(previews/f'comparison_source_f{int(ids[t]):06d}.jpg',quality=94)
        if t%20==0: print('GT_OVERLAY_FRAME',t,n,'seconds',round(time.time()-start,1),flush=True)
    cm.close()
    for enc in singles.values(): enc.close()
    frames = 3 if args.smoke else n
    checks = {str(Path(p).relative_to(out)):verify_video(p,frames) for p in [out/cmpname]+[out/v for v in names.values()]}
    binding = dict(spec_sha256=sha(args.spec),case_sha256=sha(spec['case_json']),renderer_sha256=sha(__file__),
        metric_evaluator_sha256=sha(ROOT/'scripts/ttt_horizon_evaluate.py'),label_audit=label_audit,
        first_camera_R=base['T_camera_from_world'][0,:3,:3].tolist(),yaw_degrees=ANGLES,
        view_centers=[v.tolist() for v in centers],orthographic_half_height_m=float(ymag),
        display='White prediction + cyan GT surface ghost (20%) / wireframe and silhouette; independently visible X-ray',
        labels_used_only_for_offline_visualization=True,new_inference=False,root_centered=True,
        extra_rotation_or_scale_fit=False,shared_camera_for_all_methods_and_times=True,
        prediction_sha256={e['id']:e['prediction_sha256'] for e in entries},
        baseline_root_and_cameras_unchanged=True)
    files = {str(p.relative_to(out)):sha(p) for p in list(videos.glob('*.mp4'))+list(previews.glob('*.jpg'))}
    assert clipped==0, ('Common camera clipping',clipped)
    write(mp,dict(complete=not args.smoke,binding=binding,entries=entries,frames=frames,fps=fps,width=width,height=height,
        source_frame_ids=output_frames[:frames],files=files,videos=dict(comparison=cmpname,overlays=names),
        video_checks=checks,clipped_viewports=clipped,seconds=time.time()-start,
        actual_image_inspection=False,visual_approval_automatic=False))
    print('GT_OVERLAY_COMPLETE',spec['backbone'],spec['case'],round(time.time()-start,1),flush=True)

if __name__=='__main__': main()
