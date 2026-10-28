"""CPU exact-camera overlays comparing support counts; emits no visual approval."""
import argparse,hashlib,json,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_common import read,write,sha
from ttt_horizon_visualize import case_rgb
from render_motion_overlay import Perspective,compose
from render_motion_demo import fit,font
RUN=ROOT/'assets/runs/ttt_support_count_v1'
def text(im,xy,s,size=17,color='#18334a'):ImageDraw.Draw(im).text(xy,s,font=font(size),fill=color)
def value(v):return 'NA' if v is None else f'{v:.2f}'
def metric(run,b,c,n,k):return read(run/'evaluation'/b/c/f'n{n:02d}'/f'k{k:02d}.json')
def select(run,b,panel):
    chosen=[];reasons={}
    order=lambda c:hashlib.sha256(('ttt_horizon_visual_v1/'+c['id']).encode()).hexdigest()
    for ds,num in [('bedlam',4),('emdb',2)]:
        groups=set()
        for c in sorted([c for c in panel['cases'] if c['dataset']==ds],key=order):
            g=c['source_group'] if ds=='bedlam' else c['subject']
            if g in groups:continue
            chosen.append(c);reasons[c['name']]=['predeclared_SHA_representative'];groups.add(g)
            if len(groups)==num:break
    for ds in ['bedlam','emdb']:
        key='PVE_H_Full_mm' if ds=='bedlam' else 'MVE_mm';ranked=[]
        for c in panel['cases']:
            if c['dataset']!=ds:continue
            ra=read(run/'predictions'/b/c['name']/'n02/k10.json');rz=read(run/'predictions'/b/c['name']/'n08/k10.json')
            if not ra.get('metric_eligible',True) or not rz.get('metric_eligible',True):continue
            a=metric(run,b,c['name'],2,10)['metrics'].get(key);z=metric(run,b,c['name'],8,10)['metrics'].get(key)
            if a is not None and z is not None:ranked.append((z-a,order(c),c))
        if ranked:
            delta,_,c=sorted(ranked,key=lambda x:(-x[0],x[1]))[0]
            if c['name'] not in reasons:chosen.append(c);reasons[c['name']]=[]
            reasons[c['name']].append('worst_N8_minus_N2_K10_in_'+ds)
    return chosen,reasons

def load(run,b,c,n,k,frames):
    path=run/'predictions'/b/c/f'n{n:02d}'/f'k{k:02d}.npz';rp=path.with_suffix('.json');r=read(rp);assert r['complete'] and r['prediction_sha256']==sha(path)
    m=metric(run,b,c,n,k);assert m['prediction_sha256']==r['prediction_sha256']
    with np.load(path,allow_pickle=False) as z:
        data={x:z[x].copy() for x in ['faces','K','T_camera_from_world','root_world','frame_ids','timestamps']};data['vertices_world']=z['vertices_world'][frames].copy()
    return data,dict(path=str(path),sha256=sha(path),receipt_sha256=sha(rp),status=r.get('status'),metrics=m['metrics'] if r.get('metric_eligible',True) else {key:None for key in m['metrics']},N=n,K=k)

def sheet(renderer,run,b,c,frames,rows,dest,label,reasons):
    raw,files=case_rgb(c,frames);cw,ch,header,footer=380,370,98,92;cols=6
    im=Image.new('RGB',(cw*cols,header+ch*len(frames)*len(rows)+footer),'#f7f9fc');text(im,(14,10),f'{b.upper()} | {c["name"]} | {label}',22)
    text(im,(14,43),'Same native camera and frozen root; no mesh alignment or edits. White mesh overlays actual deployment RGB.',16)
    text(im,(14,68),'X-ray visualization: natural occluder depth is unavailable. Errors are whole-clip means, not frame-selected performance.',16)
    evidence={};baseline_geometry=None
    for block,configs in enumerate(rows):
        for row,f in enumerate(frames):
            y=header+(block*len(frames)+row)*ch;source=raw[f];hh,ww=source.shape[:2];s=min(1.,900/max(hh,ww));iw,ih=max(2,round(ww*s)),max(2,round(hh*s));res=cv2.resize(source,(iw,ih))
            text(im,(8,y+5),f'RGB | local {f} / source {files[row]["source_frame_id"]}',15);im.paste(fit(res,(cw,ch-90)),(0,y+31))
            for col,(n,k) in enumerate(configs,1):
                key=f'N{n:02d}K{k:02d}'
                if key not in evidence:
                    d,e=load(run,b,c['name'],n,k,frames);evidence[key]=(d,e)
                    if baseline_geometry is None:baseline_geometry=d
                    for field in ['faces','K','T_camera_from_world','root_world','frame_ids','timestamps']:
                        assert np.array_equal(d[field],baseline_geometry[field]),('Frozen geometry differs',field,key)
                d,e=evidence[key];T=d['T_camera_from_world'][f];K=np.diag([iw/ww,ih/hh,1.])@d['K'][f];v=d['vertices_world'][row]@T[:3,:3].T+T[:3,3]
                mesh,mask=renderer.render(v,d['faces'],K,iw,ih);overlay=compose(res,mesh,mask,.68);x=cw*col
                title='Frozen K0' if k==0 else f'N={n} | K={k} | views={n*k}'
                if e['status']!='ready':title+=' | '+str(e['status'])
                text(im,(x+8,y+5),title,16);im.paste(fit(overlay,(cw,ch-90)),(x,y+31))
                m=e['metrics'];mk='PVE_H_Full_mm' if c['dataset']=='bedlam' else 'MVE_mm'
                text(im,(x+8,y+ch-49),f'{mk}={value(m.get(mk))} mm',14)
                other=('Clear='+value(m.get('PVE_Clear_Full_mm'))+' | All='+value(m.get('PVE_All_Full_mm'))) if c['dataset']=='bedlam' else 'MPJPE='+value(m.get('MPJPE_mm'))+' | whole body'
                text(im,(x+8,y+ch-25),other,14)
    y=im.height-footer;text(im,(12,y+5),'BEDLAM Hidden/Clear: controlled deployment-mask projection regions. EMDB: whole-body MVE, no natural-hidden GT.',15)
    text(im,(12,y+31),'Selection: '+', '.join(reasons),15);text(im,(12,y+57),'24 support-equivalent views excludes frontend extraction and export; actual latency and coverage are reported separately.',15)
    dest.parent.mkdir(parents=True,exist_ok=True);im.save(dest,quality=95)
    return dict(path=str(dest),sha256=sha(dest),backbone=b,case=c['name'],frames=frames,rows=rows,reasons=reasons,RGB_sources=files,predictions={k:e for k,(_,e) in evidence.items()},actual_image_inspection=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=RUN);ap.add_argument('--backbone',choices=['duomo','genmo','both'],default='both');args=ap.parse_args();run=args.run
    panel=read(run/'panel.json');old=read(ROOT/'assets/runs/ttt_horizon_v1/visual_audit/export.json');frames={s['case']:s['local_frames'] for s in old['sheets']}
    renderer=Perspective();sheets=[]
    for b in (['duomo','genmo'] if args.backbone=='both' else [args.backbone]):
        cases,reasons=select(run,b,panel)
        for c in cases:
            original_frames=frames[c['name']];fs=[original_frames[0],original_frames[1],original_frames[-1]]
            fixed=[[(2,0)]+[(n,k) for n in [1,2,4,8]] for k in [3,10]]
            budget=[[(2,0)]+[(n,24//n) for n in [1,2,4,8]]]
            for label,rows in [('fixed_K3_K10',fixed),('equal_support_calls24',budget)]:
                dest=run/'visualization'/b/(b+'__'+c['name']+'__'+label+'__RGB_OVERLAY.jpg')
                sheets.append(sheet(renderer,run,b,c,fs,rows,dest,label,reasons[c['name']]));print('EXPORTED',dest,flush=True)
    output=run/'visualization'/('export_'+args.backbone+'.json');write(output,dict(complete=True,approved=False,actual_image_inspection=False,source_sha256=sha(__file__),panel_sha256=sha(run/'panel.json'),renderer_sha256=sha(ROOT/'scripts/render_motion_overlay.py'),GPU_used=False,sheets=sheets))
if __name__=='__main__':main()
