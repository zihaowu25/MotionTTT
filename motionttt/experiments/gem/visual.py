"""Deterministic input and paired-body media; image review is never automatic."""
import json,math,os
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image,ImageDraw,ImageFont
from .runtime import ROOT,OUT,rows,load_episode,write,sha,digest,precision
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

def project(vertices,K,T):
 camera=vertices@T[:3,:3].T+T[:3,3];hom=camera@K.T
 return hom[:,:2]/np.maximum(hom[:,2:3],1e-6),camera

def raster(image,vertices,faces,K,T,color):
 uv,camera=project(vertices,K,T);h,w=image.shape[:2];tri=uv[faces];depth=camera[faces][:,:,2];finite=np.isfinite(tri).all((1,2))&(depth.min(1)>.01);valid=finite&(tri[:,:,0].max(1)>=0)&(tri[:,:,0].min(1)<w)&(tri[:,:,1].max(1)>=0)&(tri[:,:,1].min(1)<h)
 ids=np.flatnonzero(valid);order=ids[np.argsort(depth[ids].mean(1))[::-1]];canvas=image.copy();mask=np.zeros((h,w),np.uint8);base=np.asarray(color,dtype=float)
 # Vectorize per-face arithmetic; preserve the original painter order and pixels.
 vertices_per_face=camera[faces];normals=np.cross(vertices_per_face[:,1]-vertices_per_face[:,0],vertices_per_face[:,2]-vertices_per_face[:,0]);shades=.5+.5*np.abs(normals[:,2]).astype(np.float64)/np.maximum(1e-10,np.linalg.norm(normals,axis=1).astype(np.float64));colors=np.clip(base[None]*shades[:,None],0,255).astype(np.int32);points=np.clip(tri,-10000,10000).round().astype(np.int32)
 for i in order:
  cv2.fillConvexPoly(canvas,points[i],tuple(int(x) for x in colors[i]));cv2.fillConvexPoly(mask,points[i],1)
 output=image.copy();output[mask>0]=(.8*canvas[mask>0]+.2*image[mask>0]).astype(np.uint8);return output




def panel(rgb,title,uv=None,mask=None,point_color='#00bb44'):
    h,w=rgb.shape[:2];scale=min(320/w,230/h)
    image=Image.fromarray(rgb).resize((round(w*scale),round(h*scale)))
    result=Image.new('RGB',(320,260),'white');result.paste(image,(0,28));draw=ImageDraw.Draw(result)
    draw.text((4,5),title,fill='black')
    if uv is not None:
        for index,(x,y) in enumerate(uv):
            if not np.isfinite([x,y]).all():continue
            color='red' if mask is not None and mask[index] else point_color
            x,y=x*scale,y*scale+28
            draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
    return result


def input_selection():
    groups={}
    for row in rows():
        key=('train' if row['job']['split']=='train' else 'development',row['job']['source_group'])
        groups.setdefault(key,[]).append(row)
    chosen=[]
    for key in sorted(groups):
        ordered=sorted(groups[key],key=lambda r:digest(r['job']['id']))
        # Selection ignores all reconstruction errors; it can only skip a missing input.
        available=[r for r in ordered if (OUT/'inputs'/r['job']['id']/'receipt.json').exists() and
                   json.loads((OUT/'inputs'/r['job']['id']/'receipt.json').read_text())['status']=='ready']
        chosen.append((available or ordered)[0])
    return chosen


def input_audit(preview=False):
    chosen=input_selection();directory=OUT/('debug/input_audit_preview' if preview else 'input_audit');directory.mkdir(exist_ok=True)
    if preview:chosen=[r for r in chosen if (OUT/'inputs'/r['job']['id']/'receipt.json').exists()]
    from .offline import Geometry,Labels
    precision();geometry=Geometry('cpu');labels=Labels(geometry)
    sheets={};entries=[]
    for chunk in range(math.ceil(len(chosen)/4)):
        canvas=Image.new('RGB',(1920,4*290),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for offset,row in enumerate(chosen[chunk*4:(chunk+1)*4]):
            ident=row['job']['id'];ep,receipt=load_episode(row);y=offset*290
            draw.text((5,y+2),f"{row['job']['split']} | {row['job']['source_group']} | {ident[-70:]}",fill='black')
            if ep is None or not ep['supports']:
                draw.text((10,y+70),f"Retained failure: {receipt.get('reason') or receipt.get('fallback_reason')}",fill='red')
                entries.append(dict(id=ident,status=receipt['status']));continue
            obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(row['deployment_raster'])
            # Offline projected GT checks person/camera/time, never trains online weights.
            label=labels.load(row,ep,training=row['job']['split']=='train')
            gt=label['sparse'].cpu();T=obs.T_camera_from_world;K=obs.K
            camera=torch.einsum('tij,tnj->tni',T[:,:3,:3],gt)+T[:,None,:3,3]
            hom=torch.einsum('tij,tnj->tni',K,camera);gtuv=(hom[...,:2]/hom[...,2:]).numpy()
            local=[]
            active=np.flatnonzero(D.reshape(len(D),-1).any(1))
            td=int(active[len(active)//2]) if len(active) else len(D)//2
            raw_d=cv2.cvtColor(cv2.imread(str(obs.rgb_paths[td])),cv2.COLOR_BGR2RGB);raw_d[D[td]]=0
            canvas.paste(panel(raw_d,f'Original deployment D; frame {td}; GT blue',gtuv[td],point_color='blue'),(0,y+26))
            visible_uv=ep['target_uv'][td].numpy().copy();visible_uv[~ep['reliable_visible'][td].numpy()]=np.nan
            canvas.paste(panel(raw_d,'D retained; reliable GEM observations',visible_uv),(320,y+26))
            for support_index in range(2):
                support=ep['supports'][support_index]
                frames=np.flatnonzero(support['target_mask'].any(1).numpy());t=int(frames[len(frames)//2])
                raw=cv2.cvtColor(cv2.imread(str(obs.rgb_paths[t])),cv2.COLOR_BGR2RGB)
                deployed=raw.copy();deployed[D[t]]=0
                raster=load_mask(OUT/'inputs'/ident/f'support_{support_index}.npz')
                rgb=raw.copy();rgb[(D|raster)[t]]=0
                left=panel(deployed,f'Deployment frame {int(ep["frame_ids"][t])}; GT blue')
                leftdraw=ImageDraw.Draw(left);s=min(320/raw.shape[1],230/raw.shape[0])
                for x,z in gtuv[t,::8]:
                    if np.isfinite([x,z]).all():leftdraw.ellipse((x*s-1,z*s+27,x*s+1,z*s+29),fill='blue')
                visible_uv=ep['target_uv'][t].numpy().copy()
                visible_uv[~(support['anchors'][t]|support['target_mask'][t]).numpy()]=np.nan
                right=panel(rgb,f'Support {support_index+1}; red targets / green anchors',visible_uv,support['target_mask'][t].numpy())
                canvas.paste(left,(640+support_index*640,y+26));canvas.paste(right,(640+support_index*640+320,y+26))
                local.append(dict(support=support_index,frame=int(ep['frame_ids'][t]),targets=int(support['target_mask'][t].sum())))
            entries.append(dict(id=ident,source=row['job']['source_group'],split=row['job']['split'],frames=local,
                input_receipt_sha256=sha(OUT/'inputs'/ident/'receipt.json')))
        path=directory/f'sheet_{chunk:03}.jpg';canvas.save(path,quality=92);sheets[str(path)]=sha(path)
    write(directory/'manifest.json',dict(plan_sha256=sha(OUT/'plan.json'),selection='minimum SHA usable input per retained source/split; no prediction metrics',
        entries=entries,sheets=sheets,approval_required=True))


def render(model='input',rank=0,workers=1):
    if model=='input':return input_audit()
    return result_media(rank,workers)


def result_media(rank=0,workers=1):
    from .evaluation import body_model,decode_prediction
    from .offline import Geometry,Labels
    precision();body=body_model();geometry=Geometry();labels=Labels(geometry)
    summary=json.loads((OUT/'summary.json').read_text());base_methods=['g0','fixed_k3']+[f'meta{s}_k3' for s in [11,29,47]]
    if not all(m+suffix in summary['complete_models'] for m in base_methods for suffix in ['', '_pp']):
        raise ValueError('Complete raw and native-IK paired results required')
    available=rows('development');by_source={}
    for row in sorted(available,key=lambda r:digest(r['job']['id'])):by_source.setdefault(row['job']['source_group'],row)
    selected=sorted(by_source.values(),key=lambda r:digest(r['job']['source_group']))[:8]
    records=[json.loads(p.read_text()) for p in (OUT/'evaluation/meta11_k3').glob('*.json')]
    base={json.loads(p.read_text())['id']:json.loads(p.read_text()) for p in (OUT/'evaluation/g0').glob('*.json')}
    failures=sorted((r for r in records if r['metrics'] is not None and base[r['id']]['metrics'] is not None),
        key=lambda r:(r['metrics']['full_pve_h_mm']-base[r['id']]['metrics']['full_pve_h_mm'],digest(r['id'])),reverse=True)[:4]
    pp_records=[json.loads(p.read_text()) for p in (OUT/'evaluation/meta11_k3_pp').glob('*.json')]
    pp_base={json.loads(p.read_text())['id']:json.loads(p.read_text()) for p in (OUT/'evaluation/g0_pp').glob('*.json')}
    failures+=sorted((r for r in pp_records if r['metrics'] is not None and pp_base[r['id']]['metrics'] is not None),
        key=lambda r:(r['metrics']['full_pve_h_mm']-pp_base[r['id']]['metrics']['full_pve_h_mm'],digest(r['id'])),reverse=True)[:4]
    ids={r['id'] for r in failures};selected+=[r for r in available if r['job']['id'] in ids and r not in selected]
    directory=OUT/'visual_acceptance';directory.mkdir(exist_ok=True)
    write(directory/'selection.json',dict(ids=[r['job']['id'] for r in selected],methods=base_methods,
        readouts=['raw','native_ik'],rule='8 source-SHA representatives plus 4 largest signed error changes per raw/native-IK meta11',
        continuous_playback_observed=False,ordered_all_frame_review_required=True))
    manifests=[]
    tasks=[(row,suffix) for row in selected for suffix in ['', '_pp']]
    for row,suffix in tasks[rank::workers]:
        methods=[m+suffix for m in base_methods]
        ident=row['job']['id'];folder=directory/('native_ik' if suffix else 'raw')/ident;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'manifest.json').exists():continue
        ep,receipt=load_episode(row)
        if ep is None:
            write(folder/'manifest.json',dict(id=ident,unavailable=True,reason=receipt.get('reason'),media={}));continue
        invalid=[name for name in methods if json.loads((OUT/'predictions'/name/ident/'receipt.json').read_text())['status']
                 in ['input_failure','numerical_failure']]
        if invalid:
            write(folder/'manifest.json',dict(id=ident,unavailable=True,reason='Prediction numerically unavailable',
                unavailable_methods=invalid,media={}));continue
        obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(row['deployment_raster'])
        label=labels.load(row,ep,full=True);vertices={'GT':label['vertices'].cpu().numpy()}
        roots={'GT':label['root'].cpu().numpy()}
        with torch.no_grad():
            for method in methods:
                pred,_=decode_prediction(body,row,ep,method);vertices[method]=pred['vertices_world'].cpu().numpy();roots[method]=pred['root_world'].cpu().numpy()
        # Fixed common pelvis for visualization: use evaluation pose root, not independent view auto-fit.
        for method in vertices:
            mapped=geometry.sparse(torch.from_numpy(vertices[method]).cuda());roots[method]=geometry.root(mapped).cpu().numpy()
        names=list(vertices);frames=[];edges=np.flatnonzero(D.reshape(len(D),-1).any(1)[1:]!=D.reshape(len(D),-1).any(1)[:-1])+1
        chosen=sorted(set([0,len(D)//2,len(D)-1]+[int(np.clip(x+d,0,len(D)-1)) for x in edges for d in [-2,0,2]]))
        sheet=Image.new('RGB',(len(names)*240,len(chosen)*250),'white')
        ordered=[];boundary_full=[];frame_deltas=[];media={}
        writers=[];video=folder/'paired.mp4'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(len(names)*240,960))
        if not writer.isOpened():raise RuntimeError('Video writer failed')
        for t in range(len(D)):
            raw=cv2.cvtColor(cv2.imread(str(obs.rgb_paths[t])),cv2.COLOR_BGR2RGB);raw[D[t]]=0
            tiles=[];worldtiles=[];deltatiles=[];deltas={}
            for column,name in enumerate(names):
                verts=vertices[name][t];T=obs.T_camera_from_world[t].numpy();K=obs.K[t].numpy()
                cam=verts@T[:3,:3].T+T[:3,3];hom=cam@K.T;uv=hom[:,:2]/hom[:,2:]
                color=(50,185,80) if name=='GT' else (30,170,225)
                rendered=raster(raw,verts,label['faces'],K,T,color)
                image=panel(rendered,f'{name} | frame {t}').resize((240,240));tiles.append(np.asarray(image))
                centered=verts-roots[name][t]
                worlds=[]
                for axes,title in [((0,1),'front'),((2,1),'side')]:
                    camera=np.zeros_like(centered);camera[:,0]=centered[:,axes[0]]*20
                    camera[:,1]=centered[:,axes[1]]*20;camera[:,2]=20+centered[:,2 if axes[0]==0 else 0]*.001
                    intrinsics=np.array([[95,0,120],[0,95,120],[0,0,1.]])
                    world=raster(np.full((240,240,3),246,np.uint8),camera,label['faces'],intrinsics,np.eye(4),color)
                    cv2.putText(world,name+' '+title,(4,15),cv2.FONT_HERSHEY_SIMPLEX,.35,(10,10,10),1)
                    worlds.append(world)
                worldtiles.append(np.concatenate(worlds,axis=0))
                heat=rendered.copy()
                if name!='GT':
                    delta=np.linalg.norm(verts-vertices['g0'+suffix][t],axis=-1)*1000
                    colors=cv2.applyColorMap(np.clip(delta/10*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)[:,0,::-1]
                    for i in range(0,len(uv),12):
                        if cam[i,2]>.01 and np.isfinite(uv[i]).all() and 0<=uv[i,0]<heat.shape[1] and 0<=uv[i,1]<heat.shape[0]:
                            cv2.circle(heat,tuple(np.rint(uv[i]).astype(int)),2,tuple(int(x) for x in colors[i]),-1)
                    deltas[name]=dict(mean_mm=float(delta.mean()),max_mm=float(delta.max()))
                    title=f'delta vs frozen 0-10mm; max {delta.max():.1f}'
                else:title='GT; delta display NA'
                deltatiles.append(np.asarray(panel(heat,title).resize((240,240))))
                if t in chosen:sheet.paste(image,(column*240,chosen.index(t)*250))
            camera_page=np.concatenate(tiles,axis=1);ordered.append(camera_page)
            combined=np.concatenate([camera_page,np.concatenate(worldtiles,axis=1),np.concatenate(deltatiles,axis=1)],axis=0)
            frame_deltas.append(dict(frame_id=int(ep['frame_ids'][t]),timestamp=float(ep['timestamps'][t]),delta=deltas))
            if t in chosen:boundary_full.append((t,combined))
            if len(ordered)==12 or t==len(D)-1:
                page=folder/f'ordered_{t//12:03}.jpg';Image.fromarray(np.concatenate(ordered,axis=0)).save(page,quality=91)
                media[str(page)]=sha(page);ordered=[]
            writer.write(cv2.cvtColor(combined,cv2.COLOR_RGB2BGR))
        writer.release()
        import subprocess
        encoded=folder/'paired_encoded.mp4'
        subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(video),'-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','veryfast','-threads','2',str(encoded)],check=True)
        encoded.replace(video)
        path=folder/'boundaries.jpg';sheet.save(path,quality=93)
        media.update({str(p):sha(p) for p in [path,video]})
        for i in range(0,len(boundary_full),2):
            page=folder/f'boundary_all_views_{i//2:03}.jpg'
            Image.fromarray(np.concatenate([value for _,value in boundary_full[i:i+2]],axis=0)).save(page,quality=92)
            media[str(page)]=sha(page)
        difference=folder/'framewise_differences.json';write(difference,frame_deltas);media[str(difference)]=sha(difference)
        write(folder/'manifest.json',dict(id=ident,methods=methods,media=media,frames=len(D),fps=30,
            selected_boundary_frames=chosen,actual_review_required=True,shared_world_bounds=True,
            ordered_frames_exported=len(D),continuous_playback_observed=False,delta_color_range_mm=[0,10],
            delta_is_displacement_not_accuracy=True))
        manifests.append(media)
        print('rendered',ident,flush=True)
