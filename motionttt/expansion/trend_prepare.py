"""Fresh observed-v2 banks; preserved v1 banks remain diagnostic controls."""
import sys,json,time,dataclasses,fcntl
from pathlib import Path
import torch
from .common import *
from .prepare import CELLS
from .trend_support import select_trend_masks
from motionttt.contracts import RecoveryTask
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank
from motionttt.observations.raster_occlusion import load_mask,save_mask
from motionttt.data.episodes import InsufficientObservations

def phase_sha():
    return digest({str(f.relative_to(ROOT)):sha256_file(f) for f in [Path(__file__),Path(__file__).with_name('observed_support.py'),Path(__file__).with_name('trend_support.py')]})

def worker(rank,workers,split='all',limit=None,keys=None,tracks=None,kind='interior'):
    sys.path.insert(0,str(ROOT/'scripts'))
    from prepare_paper_ttt import task,tree
    from motionttt.workflow import extractor_from_config,cache_from_config,configs_for_episode
    p=load_plan();rows=(p['train_diagnostic'] if split=='train' else p['development'] if split=='development' else p['train_diagnostic']+p['development'])[rank::workers]
    if limit:rows=rows[:limit]
    a=adapter();paths=ProjectPaths.load();cfg=json.loads((OLD/'frontend_provider_config.json').read_text());extractor=extractor_from_config(cfg,paths);proposals=cache_from_config(paths)
    parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda')
    for row in rows:
        for track in tracks or ['observed_e3']:
            cells=(keys or CELLS) if track=='oracle_control' else (keys or ['same_matched_near'])
            for key in cells:
                for seed in SUPPORT_SEEDS:
                    actual_key=key if kind=='interior' else key+'-'+kind
                    dest=support_dir(row,actual_key,seed,track);dest.mkdir(parents=True,exist_ok=True)
                    with (dest/'preparation.lock').open('a+') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        receipt=dest/'receipt.json'
                        if receipt.exists():
                            old=json.loads(receipt.read_text());assert old['plan_sha256']==sha256_file(OUT/'plan.json') and old['phase_source_sha256']==phase_sha();continue
                        start=time.perf_counter();meta={'labels_read':False,'plan_sha256':sha256_file(OUT/'plan.json'),'condition_id':row['job']['id'],'key':actual_key,'track':track,'seed':seed,'support_kind':kind,'phase_source_sha256':phase_sha()}
                        if retained(row):write(receipt,dict(meta,status='unavailable',reason=row['reason'],seconds=time.perf_counter()-start));continue
                        ep,cache=original_inputs(row);raw=load_observation_bundle(row['job']['row']['observations']).to('cuda');context=ep.final_task.context
                        obs=dataclasses.replace(raw,uv=ep.targets.uv,confidence=ep.targets.confidence,reliable_visible=ep.O,features=context.features,feature_allowed=context.feature_allowed)
                        D=load_mask(Path(row['bank']).parent/'deployment.npz');settings=configs_for_episode(cfg,paths,obs)
                        try:
                            masks,selection=select_trend_masks(obs,ep.O,parts,{},None,key,seed,track,kind)
                            meta['selection']=selection
                            if kind=='wholebody':
                                meta['geometry_preflight_supports']=[info for _,_,info in masks]
                                # Fresh allowed points are a subset of O minus the erased targets.
                                # Zero original anchors in a target frame therefore cannot be repaired by extraction.
                                impossible=any(bool((M.any(-1)&ep.targets.frame_valid&~(ep.O&~M).any(-1)).any()) for _,M,_ in masks)
                                if impossible:
                                    meta['geometry_preflight_rejection']=True
                                    meta['pixel_erasure_run']=False
                                    raise InsufficientObservations('Fixed similarity loss undefined: a target frame has no possible same-frame observable anchor')
                            supports=[];details=[];cc={'final':cache['final']}
                            for i,(S,M,info) in enumerate(masks):
                                source_seed=row['job']['seed']+seed*10000+i*100
                                fresh=task(obs,a.provider,extractor,proposals,ep.O&~M,D|S,source_seed,settings)
                                supports.append(RecoveryTask(fresh,M));save_mask(dest/f'support_{i}.npz',S)
                                details.append(dict(info,path=str(dest/f'support_{i}.npz'),sha256=sha256_file(dest/f'support_{i}.npz'),targets=int(M.sum()),pixel_erasure_verified=True))
                                cc[f'support_{i}']=a.prepare(fresh,source_seed)
                            new=dataclasses.replace(ep,support=supports).validate()
                            save_episode_bank(dest/'episode.pt',new,dict(meta,selection=selection,supports=details))
                            torch.save({'contains_labels':False,'bank_sha256':sha256_file(dest/'episode.pt'),'caches':tree(cc,'cpu')},dest/'cache.pt')
                            write(receipt,dict(meta,status='ready',selection=selection,supports=details,bank=str(dest/'episode.pt'),cache=str(dest/'cache.pt'),bank_sha256=sha256_file(dest/'episode.pt'),cache_sha256=sha256_file(dest/'cache.pt'),seconds=time.perf_counter()-start))
                        except InsufficientObservations as exc:write(receipt,dict(meta,status='fallback',reason=str(exc),seconds=time.perf_counter()-start))
        print('prepared expansion',row['job']['id'],flush=True)
    a.close()
