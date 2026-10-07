"""Matched boundary visualization, reusing the corrected expansion raster renderer."""
import json,sys,subprocess
from pathlib import Path
import numpy as np,torch,cv2
from motionttt.motion_evidence.runtime import OUT,plan
from motionttt.expansion.common import ROOT,OLD,original_inputs,order,retained,write,sha256_file
from motionttt.expansion.visual import COLORS
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
from motion_difference_assets import selection

def chosen():
    names,sel=selection();candidate=next(n for n in names if n.startswith('delta_') and '_b20261005_' in n);groups={}
    for row in plan()['development']:
        if not retained(row):groups.setdefault(row['job']['source_group'],[]).append(row)
    rows=[min(groups[source],key=lambda r:order(r['job']['id'])) for source in sorted(groups,key=order)[:6]]
    records=json.loads((OUT/'evaluation/development/records.json').read_text());worst=sorted([r for r in records if candidate in r['metrics']],key=lambda r:(r['metrics'][candidate]['hidden_pve_mm']-r['metrics']['M0']['hidden_pve_mm'],order(r['id'])),reverse=True)[:4]
    selected={r['job']['id']:r for r in rows};lookup={r['job']['id']:r for r in plan()['development']}
    for r in worst:selected[r['id']]=lookup[r['id']]
    return list(selected.values()),candidate

def render(row,candidate):
    sys.path.insert(0,str(ROOT/'scripts'))
    from render_paper_ttt import raster,tile,project
    torch.set_num_threads(1);ident=row['job']['id'];ep,_=original_inputs(row,'cpu');obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(Path(row['bank']).parent/'deployment.npz');labels=json.loads((OLD/'offline_labels.json').read_text());label=labels[row['job']['row']['candidate_id']];gtfile=Path(label['labels']).parent.parent/'full_labels'/Path(label['labels']).name
    assert sha256_file(gtfile)==json.loads(gtfile.with_suffix('.json').read_text())['sha256']
    with np.load(gtfile,allow_pickle=False) as z:vertices={'GT':z['vertices_world']};faces=z['faces'];assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
    names,selected=selection();uv_ref=next(n for n in names if n.startswith('uv_pairs_') and '_b20261005_' in n);COLORS['UV_pairs']=COLORS['T2'];display=['B0','M0',uv_ref,'O2_time_budget',candidate,'GT'];body_binding={}
    for name in display[:-1]:
        path=OUT/'body_predictions'/ident/(name+'.npz');r=json.loads(path.with_suffix('.json').read_text());assert sha256_file(path)==r['sha256'];body_binding[name]=r['sha256']
        with np.load(path,allow_pickle=False) as z:vertices[name]=z['vertices_world'];assert np.array_equal(z['faces'],faces)
    destination=OUT/'visualization'/ident;destination.mkdir(parents=True,exist_ok=True);times=ep.targets.timestamps.numpy();K=ep.targets.K.numpy();T=ep.targets.T_camera_from_world.numpy();dep=row['metadata']['deployment'];first,last=dep['first_frame'],dep['stop_frame'];boundary=sorted(set([max(0,first-1),first,(first+last-1)//2,last-1,min(len(times)-1,last)]));fps=float(1/np.median(np.diff(times)))
    movies={kind:destination/(kind+'.mp4') for kind in ['paired_camera','paired_world','difference']};writers={kind:cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,size) for (kind,path),size in zip(movies.items(),[(1820,300),(1300,600),(520,300)])};assert all(w.isOpened() for w in writers.values());sheets={kind:[] for kind in ['camera_boundary','world_boundary','difference_boundary']}
    world_names=['B0','M0','O2_time_budget',candidate,'GT'];allverts=np.concatenate([v[::8,::20] for v in vertices.values()]).reshape(-1,3);center=np.median(allverts,0);extent=max(2.,float(np.quantile(abs(allverts-center),.995))*2.5);per_frame=[]
    for t,path in enumerate(obs.rgb_paths):
        source=cv2.imread(str(path));assert source is not None;rgb=cv2.cvtColor(source,cv2.COLOR_BGR2RGB);rgb[D[t]]=0;panels=[tile(rgb,f'input f{t} {times[t]:.2f}s')]
        for name in display:
            key='candidate' if name==candidate else 'UV_pairs' if name==uv_ref else name;panels.append(tile(raster(rgb,vertices[name][t],faces,K[t],T[t],COLORS[key]),key))
        camera_page=np.concatenate(panels,1);writers['paired_camera'].write(cv2.cvtColor(camera_page,cv2.COLOR_RGB2BGR))
        world_rows=[]
        for axes,title in [((0,1),'front X/-Y up'),((2,1),'side Z/-Y up')]:
            panels=[]
            for name in world_names:
                verts=vertices[name][t]-center;cam=np.zeros_like(verts);cam[:,0]=verts[:,axes[0]]*20;cam[:,1]=verts[:,axes[1]]*20;cam[:,2]=20+verts[:,2 if axes[0]==0 else 0]*.001;cameraK=np.array([[230/extent,0,130],[0,230/extent,160],[0,0,1.]])
                key='candidate' if name==candidate else name;image=raster(np.full((300,260,3),246,np.uint8),cam,faces,cameraK,np.eye(4),COLORS[key]);cv2.putText(image,f'{key} {title}',(4,18),cv2.FONT_HERSHEY_SIMPLEX,.4,(10,10,10),1);panels.append(image)
            world_rows.append(np.concatenate(panels,1))
        world_page=np.concatenate(world_rows,0);writers['paired_world'].write(cv2.cvtColor(world_page,cv2.COLOR_RGB2BGR))
        delta=np.linalg.norm(vertices[candidate][t]-vertices['M0'][t],axis=-1)*1000;uv,cam=project(vertices[candidate][t],K[t],T[t]);heat=rgb.copy();color=cv2.applyColorMap(np.clip(delta/10*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)[:,0,::-1]
        for i in range(0,len(delta),8):
            if cam[i,2]>.01 and np.isfinite(uv[i]).all() and 0<=uv[i,0]<heat.shape[1] and 0<=uv[i,1]<heat.shape[0]:cv2.circle(heat,tuple(np.rint(uv[i]).astype(int)),2,tuple(int(c) for c in color[i]),-1)
        difference_page=np.concatenate([tile(rgb,f'input f{t}'),tile(heat,'candidate-M0: 0 to 10mm')],1);writers['difference'].write(cv2.cvtColor(difference_page,cv2.COLOR_RGB2BGR));per_frame.append({'frame_id':int(ep.targets.frame_ids[t]),'timestamp':float(times[t]),'full_mean_update_mm':float(delta.mean()),'full_max_update_mm':float(delta.max())})
        if t in boundary:
            for key,page in [('camera_boundary',camera_page),('world_boundary',world_page),('difference_boundary',difference_page)]:sheets[key].append((t,page))
    for writer in writers.values():writer.release()
    for path in movies.values():
        encoded=path.with_name(path.stem+'_encoded.mp4');subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(path),'-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','veryfast','-threads','2',str(encoded)],check=True);encoded.replace(path)
    images=[]
    for kind,pages in sheets.items():
        for start in range(0,len(pages),3):
            group=pages[start:start+3];path=destination/f'{kind}_{start//3+1:02d}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.concatenate([im for _,im in group],0),cv2.COLOR_RGB2BGR));images.append({'path':str(path),'sha256':sha256_file(path),'kind':kind,'frame_ids':[int(ep.targets.frame_ids[t]) for t,_ in group]})
    export={'id':ident,'source_group':row['job']['source_group'],'candidate_variant':candidate,'body_prediction_sha256':body_binding,'sheets':images,'videos':[{'path':str(path),'sha256':sha256_file(path),'frames':len(times),'fps':fps} for path in movies.values()],'framewise_update':per_frame,'actual_image_inspection':False,'continuous_video_inspection':False,'root_policy':'shared frozen root, no trajectory correction claim','GT_loaded_for_visual_evaluation_only':True,'world_axes':'Dataset -Y up, common clip-wide center and scale','difference_color_range_mm':[0,10],'difference_render':'every8 full-mesh vertex shown as projected colored point'};write(destination/'export.json',export);print('rendered',ident,flush=True);return export

def worker(rank,workers):
    rows,candidate=chosen()
    for row in rows[rank::workers]:
        path=OUT/'visualization'/row['job']['id']/'export.json'
        if path.exists():
            previous=json.loads(path.read_text());assert previous['candidate_variant']==candidate
            for media in previous['sheets']+previous['videos']:assert sha256_file(media['path'])==media['sha256']
            continue
        render(row,candidate)

def summarize():
    rows,candidate=chosen();write(OUT/'visualization/export.json',{'plan_sha256':sha256_file(OUT/'plan.json'),'renderer_sha256':sha256_file(Path(__file__)),'candidate':candidate,'cases':[json.loads((OUT/'visualization'/r['job']['id']/'export.json').read_text()) for r in rows],'actual_image_inspection':False,'continuous_video_inspection':False,'preselected_sources':6,'added_worst_cases':4})
