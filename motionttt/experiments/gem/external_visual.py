"""Direct-file EMDB input audit. Annotations are only for offline review."""
import json,math
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .runtime import DATA,OUT,write,sha,digest
from .external import EXTERNAL,jobs,read,load_input,input_arrays
from .visual import panel
from motionttt.observations.raster_occlusion import load_mask


def input_audit():
    groups={}
    for job in jobs():groups.setdefault((job['track'],job['sequence'].split('_')[0]),[]).append(job)
    selected=[]
    for key,values in sorted(groups.items()):
        ordered=sorted(values,key=lambda j:digest(j['id']))
        usable=[j for j in ordered if read(EXTERNAL/'inputs'/j['track']/j['id']/'receipt.json')['status']=='ready']
        selected.append((usable or ordered)[0])
    directory=EXTERNAL/'input_audit';directory.mkdir(parents=True,exist_ok=True)
    sheets={};entries=[]
    for page in range(math.ceil(len(selected)/4)):
        canvas=Image.new('RGB',(1920,1160),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for row,job in enumerate(selected[page*4:(page+1)*4]):
            y=row*290;ep,receipt=load_input(job)
            draw.text((5,y+2),job['track']+' | '+job['sequence'],fill='black')
            if ep is None or not ep['supports']:
                draw.text((10,y+60),'Retained unavailable input: '+str(receipt.get('reason') or receipt.get('fallback_reason')),fill='red')
                entries.append(dict(id=job['id'],track=job['track'],status=receipt['status']));continue
            obs,paths,_,_,_=input_arrays(job);center=len(paths)//2
            chunk=next(c for c in job['chunks'] if int(ep['frame_ids'][center]) in c['source_frames'])
            data=DATA/'EMDB/prepared/evaluation_v1'/chunk['id'];label_receipt=read(data/'offline_labels_receipt.json')
            if sha(label_receipt['labels'])!=label_receipt['labels_sha256']:raise ValueError('Audit labels changed')
            loc=chunk['source_frames'].index(int(ep['frame_ids'][center]))
            with np.load(label_receipt['labels'],allow_pickle=False) as z:gt=z['joints_world'][loc].copy()
            with np.load(read(data/'input_manifest.json')['camera'],allow_pickle=False) as z:
                raw=z['T_camera_from_world'].astype(np.float64);K=z['K'][loc]
            T=raw[loc]@np.linalg.inv(raw[0]);camera=gt@T[:3,:3].T+T[:3,3];hom=camera@K.T;uv=hom[:,:2]/hom[:,2:]
            rgb=cv2.cvtColor(cv2.imread(str(paths[center])),cv2.COLOR_BGR2RGB)
            canvas.paste(panel(rgb,f'Original RGB frame {int(ep["frame_ids"][center])}; GT blue',uv,point_color='blue'),(0,y+26))
            visible=ep['target_uv'][center].numpy().copy();visible[~ep['reliable_visible'][center].numpy()]=np.nan
            canvas.paste(panel(rgb,'Fresh GEM observations; reliable only',visible),(320,y+26))
            details=[]
            for i,support in enumerate(ep['supports']):
                frames=np.flatnonzero(support['target_mask'].any(1).numpy());t=int(frames[len(frames)//2])
                rgb=cv2.cvtColor(cv2.imread(str(paths[t])),cv2.COLOR_BGR2RGB)
                canvas.paste(panel(rgb,f'Original same-video frame {int(ep["frame_ids"][t])}'),(640+i*640,y+26))
                raster=load_mask(EXTERNAL/'inputs'/job['track']/job['id']/f'support_{i}.npz');rgb[raster[t]]=0
                target=ep['target_uv'][t].numpy().copy();target[~(support['target_mask'][t]|support['anchors'][t]).numpy()]=np.nan
                canvas.paste(panel(rgb,'Actual RGB mask; red recovery / green anchors',target,support['target_mask'][t].numpy()),(960+i*640,y+26))
                details.append(dict(index=i,frame=int(ep['frame_ids'][t])))
            entries.append(dict(id=job['id'],track=job['track'],status=receipt['status'],supports=details,
                input_receipt_sha256=sha(EXTERNAL/'inputs'/job['track']/job['id']/'receipt.json')))
        file=directory/f'sheet_{page:03}.jpg';canvas.save(file,quality=93);sheets[str(file)]=sha(file)
    write(directory/'manifest.json',dict(plan_sha256=sha(EXTERNAL/'plan.json'),sheets=sheets,entries=entries,
        selection='minimum SHA usable input per subject and track; no prediction errors',actual_review_required=True))


if __name__=='__main__':input_audit()


def result_media(rank=0,workers=1):
    import torch,subprocess
    from .evaluation import body_model
    from .visual import raster
    from .runtime import ROOT,precision,config
    from pathlib import Path
    import joblib
    precision();body=body_model()
    mapping=torch.from_numpy(np.asarray(joblib.load(ROOT/'assets/body_models/conversion/smplx2smpl.pkl')['matrix'],np.float32).squeeze()).cuda()
    reg=torch.load(Path(config()['upstream_root'])/'gem/utils/body_model/smpl_neutral_J_regressor.pt',map_location='cpu',weights_only=True).numpy()
    methods=['g0','fixed','meta11','meta29','meta47'];selected=[]
    for track in ['known_chunks','known_full']:
        available=jobs(track);bysequence={}
        for job in sorted(available,key=lambda j:digest(j['id'])):bysequence.setdefault(job['sequence'],job)
        selected.extend(sorted(bysequence.values(),key=lambda j:digest(j['sequence']))[:2])
    # Include the two largest signed whole-sequence MVE changes in any seed.
    scores=[]
    for job in jobs('known_full'):
        base=read(EXTERNAL/'evaluation/known_full/g0'/(job['id']+'.json'))
        if base['metrics'] is None:continue
        vv=[read(EXTERNAL/'evaluation/known_full'/m/(job['id']+'.json')) for m in methods[2:]]
        bad=max((v['metrics']['MVE_mm']-base['metrics']['MVE_mm'] for v in vv if v['metrics'] is not None),default=-np.inf)
        if np.isfinite(bad):scores.append((bad,job))
    for _,job in sorted(scores,key=lambda x:(x[0],digest(x[1]['id'])),reverse=True)[:2]:
        if job not in selected:selected.append(job)
    directory=EXTERNAL/'visual_acceptance';directory.mkdir(exist_ok=True)
    write(directory/'selection.json',dict(jobs=[dict(id=j['id'],track=j['track']) for j in selected],
        rule='2 source-SHA representatives per track, plus 2 largest signed whole-sequence changes across all Meta seeds',
        full_video_windows='first, middle and last 120 frames; overlapping frames shown once',
        continuous_playback_observed=False,whole_long_video_visually_inspected=False))
    for job in selected[rank::workers]:
        folder=directory/job['track']/job['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'manifest.json').exists():continue
        ep,inp=load_input(job)
        invalid=[m for m in methods if read(EXTERNAL/'predictions'/job['track']/m/job['id']/'receipt.json')['status'] in ['input_failure','numerical_failure']]
        if ep is None or invalid:
            write(folder/'manifest.json',dict(id=job['id'],track=job['track'],unavailable=True,methods_unavailable=invalid,media={}));continue
        obs,paths,_,_,_=input_arrays(job);length=len(paths)
        indices=sorted(set(range(min(120,length)))|set(range(max(0,length//2-60),min(length,length//2+60)))|set(range(max(0,length-120),length)))
        if job['track']=='known_chunks':indices=list(range(length))
        arrays={}
        for m in methods:
            receipt=read(EXTERNAL/'predictions'/job['track']/m/job['id']/'receipt.json')
            file=EXTERNAL/'predictions'/job['track']/m/job['id']/'body.npz'
            if sha(file)!=receipt['prediction_sha256']:raise ValueError('Reviewed prediction changed')
            with np.load(file,allow_pickle=False) as z:params={k:z[k].copy() for k in ['betas','body_pose','global_orient','transl']}
            chunks=[]
            with torch.no_grad():
                for first in range(0,len(indices),120):
                    ix=indices[first:first+120];v=body(**{k:torch.from_numpy(p[ix]).cuda() for k,p in params.items()}).vertices
                    chunks.append(torch.einsum('vs,tsc->tvc',mapping,v).cpu().numpy())
            arrays[m]=np.concatenate(chunks)
        gt=[];faces=None;label_cache={}
        for t in indices:
            source_frame=int(ep['frame_ids'][t]);c=next(c for c in job['chunks'] if source_frame in c['score_frames'])
            if c['id'] not in label_cache:
                data=DATA/'EMDB/prepared/evaluation_v1'/c['id'];receipt=read(data/'offline_labels_receipt.json')
                if sha(receipt['labels'])!=receipt['labels_sha256']:raise ValueError('Reviewed annotation changed')
                with np.load(receipt['labels'],allow_pickle=False) as z:values={k:z[k].copy() for k in ['vertices_world','faces']}
                with np.load(read(data/'input_manifest.json')['camera'],allow_pickle=False) as z:raw=z['T_camera_from_world'].astype(np.float64)
                label_cache[c['id']]=(values,raw@np.linalg.inv(raw[0]))
            values,relative=label_cache[c['id']];loc=c['source_frames'].index(source_frame)
            T=relative[loc];gt.append(values['vertices_world'][loc]@T[:3,:3].T+T[:3,3]);faces=values['faces']
        arrays={'GT':np.stack(gt),**arrays};names=list(arrays);media={};ordered=[];boundary=[]
        movie=folder/'paired_windows.mp4';writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*'mp4v'),30,(len(names)*240,720))
        if not writer.isOpened():raise RuntimeError('External video writer failed')
        for n,t in enumerate(indices):
            rgb=cv2.cvtColor(cv2.imread(str(paths[t])),cv2.COLOR_BGR2RGB);tiles=[];front=[];side=[]
            for name in names:
                v=arrays[name][n]
                tiles.append(np.asarray(panel(raster(rgb,v,faces,obs.K[t].numpy(),np.eye(4),(50,185,80) if name=='GT' else (30,170,225)),f'{name} frame {int(ep["frame_ids"][t])}').resize((240,240))))
                center=(reg[1:3]@v).mean(0);centered=v-center
                for axes,destination in [((0,1),front),((2,1),side)]:
                    camera=np.zeros_like(centered);camera[:,0]=centered[:,axes[0]]*20;camera[:,1]=centered[:,axes[1]]*20
                    camera[:,2]=20+centered[:,2 if axes[0]==0 else 0]*.001
                    K=np.array([[95,0,120],[0,95,120],[0,0,1.]])
                    destination.append(raster(np.full((240,240,3),246,np.uint8),camera,faces,K,np.eye(4),(50,185,80) if name=='GT' else (30,170,225)))
            camera=np.concatenate(tiles,axis=1);frame=np.concatenate([camera,np.concatenate(front,axis=1),np.concatenate(side,axis=1)],axis=0)
            ordered.append(camera);writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            if n in [0,len(indices)//2,len(indices)-1] or n%120 in [0,59,119]:boundary.append((t,frame))
            if len(ordered)==12 or n==len(indices)-1:
                file=folder/f'ordered_{n//12:03}.jpg';Image.fromarray(np.concatenate(ordered,axis=0)).save(file,quality=92);media[str(file)]=sha(file);ordered=[]
        writer.release();encoded=folder/'paired_encoded.mp4'
        subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(movie),'-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','veryfast','-threads','2',str(encoded)],check=True);encoded.replace(movie);media[str(movie)]=sha(movie)
        for n in range(0,len(boundary),2):
            file=folder/f'boundary_{n//2:03}.jpg';Image.fromarray(np.concatenate([im for _,im in boundary[n:n+2]],axis=0)).save(file,quality=93);media[str(file)]=sha(file)
        write(folder/'manifest.json',dict(id=job['id'],track=job['track'],media=media,source_frames=[int(ep['frame_ids'][t]) for t in indices],
            frames=len(indices),fps=30,ordered_frames_exported=len(indices),original_video_frames=length,
            view='camera mesh overlay plus body-centered camera-coordinate front/side; fixed 95px/m scale',
            window_cuts_are_display_only=True,whole_sequence_generation=job['track']=='known_full',
            whole_long_video_visually_inspected=False,continuous_playback_observed=False,actual_review_required=True))
