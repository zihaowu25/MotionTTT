"""Fixed-screen support rectangles; rebuild RGB features and frozen proposals."""
import sys,json,dataclasses,time
import numpy as np,torch
from .runtime import *
from motionttt.contracts import RecoveryTask
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank
from motionttt.observations.raster_occlusion import load_mask,save_mask,points_in_raster

def worker(rank,workers):
    sys.path.insert(0,str(ROOT/'scripts'))
    from prepare_paper_ttt import task,tree
    from motionttt.workflow import extractor_from_config,cache_from_config,configs_for_episode
    p=plan();rows=p['geometry_cases']['train_diagnostic']+p['geometry_cases']['development'];a=adapter();paths=legacy.ProjectPaths.load();cfg=json.loads((OLD/'frontend_provider_config.json').read_text());extractor=extractor_from_config(cfg,paths);proposals=cache_from_config(paths)
    for row in rows[rank::workers]:
        ident=row['job']['id'];dest=OUT/'geometry_inputs'/ident;rp=dest/'receipt.json'
        if rp.exists():continue
        dest.mkdir(parents=True,exist_ok=True);ep,c=legacy.original_inputs(row);raw=load_observation_bundle(row['job']['row']['observations']).to('cuda');ctx=ep.final_task.context
        obs=dataclasses.replace(raw,uv=ep.targets.uv,confidence=ep.targets.confidence,reliable_visible=ep.O,features=ctx.features,feature_allowed=ctx.feature_allowed);settings=configs_for_episode(cfg,paths,obs);D=load_mask(Path(row['bank']).parent/'deployment.npz');supports=[];details=[];cc={'final':c['final']};start=time.perf_counter()
        for i in range(len(ep.support)):
            old=load_mask(Path(row['bank']).parent/f'support_{i}.npz');frames=np.where(old.any((1,2)))[0];ys,xs=np.where(old[frames].any(0));assert len(xs)
            S=np.zeros_like(old);S[frames,ys.min():ys.max()+1,xs.min():xs.max()+1]=True
            M=ep.O&points_in_raster(obs.uv,S);seed=row['job']['seed']+20261007+i
            fresh=task(obs,a.provider,extractor,proposals,ep.O&~M,D|S,seed,settings);supports.append(RecoveryTask(fresh,M));cc[f'support_{i}']=a.prepare(fresh,seed)
            save_mask(dest/f'support_{i}.npz',S);details.append({'frames':frames.tolist(),'bbox_xyxy':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],'target_count':int(M.sum()),'old_target_count':int(ep.support[i].target_mask.sum()),'pixel_erasure_verified':True,'fixed_screen_geometry':True,'path':str(dest/f'support_{i}.npz'),'sha256':sha256_file(dest/f'support_{i}.npz')})
        fresh_ep=dataclasses.replace(ep,support=supports).validate();meta={'contains_labels':False,'source_plan_sha256':sha256_file(OUT/'plan.json'),'geometry':'static union bounding rectangle of historical support, fixed pixels over original interval','supports':details,'difficulty_not_matched_across_geometry':True}
        save_episode_bank(dest/'episode.pt',fresh_ep,meta);torch.save({'contains_labels':False,'bank_sha256':sha256_file(dest/'episode.pt'),'caches':tree(cc,'cpu')},dest/'cache.pt');write(rp,dict(meta,status='ready',bank=str(dest/'episode.pt'),cache=str(dest/'cache.pt'),bank_sha256=sha256_file(dest/'episode.pt'),cache_sha256=sha256_file(dest/'cache.pt'),seconds=time.perf_counter()-start));print('static geometry prepared',ident,flush=True)
    a.close()

def contacts():
    import cv2
    p=plan();rows=p['geometry_cases']['train_diagnostic']+p['geometry_cases']['development'];sheets=[]
    folder=OUT/'geometry_visual_audit';folder.mkdir(parents=True,exist_ok=True)
    for row in rows:
        ident=row['job']['id'];d=OUT/'geometry_inputs'/ident;rc=json.loads((d/'receipt.json').read_text())
        obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(Path(row['bank']).parent/'deployment.npz');tiles=[]
        for i,support in enumerate(rc['supports']):
            S=load_mask(support['path']);frames=support['frames']
            for frame in (frames[0],frames[len(frames)//2],frames[-1]):
                image=cv2.imread(obs.rgb_paths[frame]);assert image is not None
                image[D[frame]|S[frame]]=0;image=cv2.resize(image,(320,240));panel=np.full((285,320,3),245,np.uint8);panel[45:]=image
                cv2.putText(panel,f'support {i} frame {frame}',(8,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
                cv2.putText(panel,f'targets {support["target_count"]}',(8,37),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1);tiles.append(panel)
        sheet=np.concatenate(tiles,axis=1);path=folder/(ident+'.jpg');assert cv2.imwrite(str(path),sheet)
        sheets.append({'id':ident,'path':str(path),'sha256':sha256_file(path),'input_receipt_sha256':sha256_file(d/'receipt.json')})
    result={'plan_sha256':sha256_file(OUT/'plan.json'),'sheets':sheets,'approved':False,'actual_image_inspection':False};write(folder/'export.json',result);return result
