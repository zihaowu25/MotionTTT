"""Offline paired full-body media, with SHA-bound selection and no visual approval."""
import argparse,sys,os,json,hashlib,concurrent.futures,subprocess
from pathlib import Path
import numpy as np
import cv2
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from motionttt.runtime import sha256_file

def render(payload):
    row,folder,models,reference,bindings=payload
    from motionttt.ttt.inputs import load_inputs
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.observations.raster_occlusion import load_mask
    from render_paper_ttt import raster,tile,project
    torch.set_num_threads(1)
    folder=Path(folder);ident=row['job']['id'];dest=folder/'visualization'/ident;dest.mkdir(parents=True,exist_ok=True)
    ep,_=load_inputs(row,'cpu');obs=load_observation_bundle(row['job']['row']['observations']);mask=load_mask(Path(row['bank']).parent/'deployment.npz')
    labels=json.loads((folder/'offline_labels.json').read_text());label=labels[row['job']['row']['candidate_id']]
    gt=Path(label['labels']).parent.parent/'full_labels'/Path(label['labels']).name
    receipt=json.loads(gt.with_suffix('.json').read_text());assert sha256_file(gt)==receipt['sha256']
    with np.load(gt,allow_pickle=False) as z:
        vertices={'GT':z['vertices_world']};faces=z['faces'];assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
    media_bind={'GT':sha256_file(gt)}
    for labelname,model,variant in [('B0',reference,'B0'),*[(n,n,'static' if n.startswith('static') else 'TTT') for n in models]]:
        source=folder/'predictions'/model/ident;r=json.loads((source/'receipt.json').read_text())
        assert r['labels_read'] is False and r['plan_sha256']==bindings['plan_sha256']
        p=source/(variant+'_body.npz');assert sha256_file(p)==r['variants'][variant]['body_sha256']
        with np.load(p,allow_pickle=False) as z:
            vertices[labelname]=z['vertices_world'];assert np.array_equal(z['faces'],faces) and np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
        media_bind[labelname]=r['variants'][variant]['body_sha256']
    times=ep.targets.timestamps.numpy();K=ep.targets.K.numpy();T=ep.targets.T_camera_from_world.numpy();dep=row['metadata']['deployment'];first,last=dep['first_frame'],dep['stop_frame']
    boundaries=sorted({max(0,first-1),first,(first+last-1)//2,last-1,min(len(times)-1,last)})
    display=['B0',*models,'GT'];colors={n:c for n,c in zip(display,[(225,85,65),(30,170,225),(175,95,210),(200,135,45),(90,145,155),(50,185,80)])};colors['GT']=(50,185,80)
    fps=1/np.median(np.diff(times));paths={n:dest/(n+'.mp4') for n in ['paired_camera','paired_world','difference']}
    sizes={'paired_camera':(260*(len(display)+1),300),'paired_world':(260*len(display),600),'difference':(520,300)}
    writers={n:cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),fps,sizes[n]) for n,p in paths.items()};assert all(w.isOpened() for w in writers.values())
    limits=np.concatenate([v[::8,::20] for v in vertices.values()]).reshape(-1,3);center=np.median(limits,0);extent=max(2.,float(np.quantile(abs(limits-center),.995))*2.5)
    sheets={n:[] for n in paths};delta_frames=[];comp=models[-1]
    for t,p in enumerate(obs.rgb_paths):
        rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB);rgb[mask[t]]=0
        camera=np.concatenate([tile(rgb,f'input f{t} {times[t]:.2f}s')]+[tile(raster(rgb,vertices[n][t],faces,K[t],T[t],colors[n]),n[:36]) for n in display],1)
        worlds=[]
        for axes,title in [((0,1),'front X/-Y up'),((2,1),'side Z/-Y up')]:
            tiles=[]
            for n in display:
                v=vertices[n][t]-center;cam=np.zeros_like(v);cam[:,0]=v[:,axes[0]]*20;cam[:,1]=v[:,axes[1]]*20;cam[:,2]=20+v[:,2 if axes[0]==0 else 0]*.001
                kc=np.array([[230/extent,0,130],[0,230/extent,160],[0,0,1.]])
                im=raster(np.full((300,260,3),246,np.uint8),cam,faces,kc,np.eye(4),colors[n]);cv2.putText(im,n[:32],(4,17),cv2.FONT_HERSHEY_SIMPLEX,.34,(10,10,10),1);cv2.putText(im,title,(4,33),cv2.FONT_HERSHEY_SIMPLEX,.35,(10,10,10),1);tiles.append(im)
            worlds.append(np.concatenate(tiles,1))
        world=np.concatenate(worlds,0)
        delta=np.linalg.norm(vertices[comp][t]-vertices['B0'][t],axis=-1)*1000;uv,cam=project(vertices[comp][t],K[t],T[t]);heat=rgb.copy();cs=cv2.applyColorMap(np.clip(delta/10*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)[:,0,::-1]
        for i in range(0,len(delta),8):
            if cam[i,2]>.01 and np.isfinite(uv[i]).all() and 0<=uv[i,0]<heat.shape[1] and 0<=uv[i,1]<heat.shape[0]:cv2.circle(heat,tuple(np.rint(uv[i]).astype(int)),2,tuple(int(c) for c in cs[i]),-1)
        difference=np.concatenate([tile(rgb,f'input f{t}'),tile(heat,'candidate-B0: 0 to 10 mm')],1)
        for name,page in [('paired_camera',camera),('paired_world',world),('difference',difference)]:
            writers[name].write(cv2.cvtColor(page,cv2.COLOR_RGB2BGR))
            if t in boundaries:sheets[name].append((t,page))
        delta_frames.append({'frame_id':int(ep.targets.frame_ids[t]),'timestamp':float(times[t]),'mean_delta_mm':float(delta.mean()),'max_delta_mm':float(delta.max())})
    for w in writers.values():w.release()
    for p in paths.values():
        q=p.with_name(p.stem+'_encoded.mp4');subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(p),'-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','veryfast','-threads','2',str(q)],check=True);q.replace(p)
    images=[]
    for kind,pages in sheets.items():
        for i in range(0,len(pages),3):
            group=pages[i:i+3];p=dest/f'{kind}_boundary_{i//3+1:02d}.jpg';assert cv2.imwrite(str(p),cv2.cvtColor(np.concatenate([im for _,im in group],0),cv2.COLOR_RGB2BGR))
            images.append({'path':str(p),'sha256':sha256_file(p),'frame_ids':[int(ep.targets.frame_ids[t]) for t,_ in group],'kind':kind})
    result={'id':ident,'source_group':row['job']['source_group'],'bindings':bindings,'body_sha256':media_bind,'sheets':images,'videos':[{'path':str(p),'sha256':sha256_file(p),'frames':len(times),'fps':float(fps)} for p in paths.values()],'framewise_differences':delta_frames,'actual_image_inspection':False,'continuous_video_inspection':False,'root_policy':'same-input frozen B0','renderer':'CPU triangle painter with common camera and world limits; 10475 vertices','methods':display,'GT_for_offline_visual_evaluation_only':True,'difference_reference':'B0'}
    from motionttt.pose_recovery.runtime import write
    write(dest/'export.json',result);print('rendered',ident,flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--models',nargs='+',required=True);p.add_argument('--reference',required=True);p.add_argument('--cases',type=int,default=12);p.add_argument('--worst',type=int,default=4);p.add_argument('--workers',type=int,default=8);p.add_argument('--debug',action='store_true');x=p.parse_args()
    if not 1<=x.cases<=12 or not 0<=x.worst<=4 or not 1<=x.workers<=16 or len(x.models)>4:raise ValueError('Declared visual budget exceeded')
    os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    from motionttt.pose_recovery.runtime import OUT,gate,write,digest,rows
    plan=gate();assert x.debug==plan['debug_only'];binding={'plan_sha256':sha256_file(OUT/'plan.json'),'index_sha256':sha256_file(OUT/'episode_index.json'),'renderer_sha256':sha256_file(Path(__file__)),'debug_only':x.debug,'models':x.models,'reference':x.reference}
    selected_path=OUT/'visualization/selection.json';available=rows(None,False);groups={}
    for row in available:
        if row['status']!='input_failure':groups.setdefault(row['job']['source_group'],[]).append(row)
    ids=[min(groups[g],key=lambda r:digest(r['job']['id']))['job']['id'] for g in sorted(groups,key=digest)[:x.cases]]
    preselected=list(ids)
    if x.worst:
        data=json.loads((OUT/'evaluation'/(x.models[-1]+'.json')).read_text());variant='static' if x.models[-1].startswith('static') else 'TTT'
        scores=[r for r in data['records'] if variant in r['metrics'] and all(r['metrics'][m].get('full_hidden_pve_mm') is not None for m in ['B0',variant])]
        for r in sorted(scores,key=lambda r:(r['metrics'][variant]['full_hidden_pve_mm']-r['metrics']['B0']['full_hidden_pve_mm'],digest(r['id'])),reverse=True)[:x.worst]:
            if r['id'] not in ids:ids.append(r['id'])
    selection={'bindings':binding,'sha_preselected_ids':preselected,'added_worst_ids':[i for i in ids if i not in preselected],'ids':ids,'unavailable_ids':[r['job']['id'] for r in available if r['status']=='input_failure']}
    if selected_path.exists():assert json.loads(selected_path.read_text())==selection
    else:write(selected_path,selection)
    byid={r['job']['id']:r for r in available};tasks=[];outputs=[]
    for ident in ids:
        export=OUT/'visualization'/ident/'export.json'
        if export.exists():
            old=json.loads(export.read_text());assert old['bindings']==binding and all(sha256_file(m['path'])==m['sha256'] for m in old['sheets']+old['videos']);outputs.append(old)
        else:tasks.append((byid[ident],str(OUT),x.models,x.reference,binding))
    with concurrent.futures.ProcessPoolExecutor(max_workers=x.workers) as pool:outputs.extend(pool.map(render,tasks))
    write(OUT/'visualization/export.json',{'selection_sha256':sha256_file(selected_path),'bindings':binding,'cases':sorted(outputs,key=lambda r:digest(r['id'])),'actual_image_inspection':False,'continuous_video_inspection':False})

if __name__=='__main__':main()
