"""Fresh physical support banks on frozen, reviewed deployment inputs."""
import sys,json,time,dataclasses,fcntl,itertools
from pathlib import Path
import numpy as np,torch
from .common import *
from .support import select_masks
from motionttt.contracts import RecoveryTask
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episode_bank import save_episode_bank
from motionttt.observations.raster_occlusion import load_mask,save_mask
from motionttt.data.episodes import InsufficientObservations

CELLS=['_'.join(x) for x in itertools.product(['same','other'],['matched','mismatched'],['near','far'])]

def plan():
    if (OUT/'plan.json').exists():return load_plan()
    rows=json.loads((OLD/'episode_index.json').read_text());groups={}
    for r in rows:
        if r['job']['split']=='train':groups.setdefault(r['job']['source_group'],{}).setdefault(r['job']['row']['candidate_id'],[]).append(r)
    sources=sorted(groups,key=order)[:12];train=[]
    for s in sources:
        for cid in sorted(groups[s],key=order)[:2]:train.extend(sorted(groups[s][cid],key=lambda r:r['job']['part']))
    dev=[r for r in rows if r['job']['split']!='train']
    files=[f for f in (ROOT/'motionttt/expansion').glob('*.py') if f.name not in ('evaluate.py','review.py')]+list((ROOT/'scripts').glob('*expansion*.py'))
    files+=list((ROOT/'motionttt/ttt').glob('*.py'))+[ROOT/'motionttt/backbones/diffusion_adapter.py',ROOT/'motionttt/observations/raster_occlusion.py']
    p={'version':'ttt_expansion_v1','old_index_sha256':sha256_file(OLD/'episode_index.json'),'historical_source':'334c19a15589c98a8d1e6051d2064a565fface60','source_files':{str(f.relative_to(ROOT)):sha256_file(f) for f in sorted(files)},'train_diagnostic':train,'development':dev,'cells':CELLS,'support_seeds':SUPPORT_SEEDS,'basis_seeds':BASIS_SEEDS,'old_sealed_used_for_selection':False,'precision':'FP32, TF32 false after provider load; fresh B0/M0/T2/O2 controls; deployment camera/lifting/root cache retained','source_selection':'SHA first12 train sources, first2 clips, arm+leg; all112 development','promotion':{'hidden_gain_over_M0_mm':1.,'positive_source_fraction':.7,'visible_increase_max_mm':.5,'boundary_velocity_increase_max_mm_s':1.,'tail5mm_fraction_increase_max':.02},'protocol':'two physical supports; all erased targets retained; no GT in preparation/inference; oracle-control separate from observed','offline_labels':str(OLD/'offline_labels.json')}
    write(OUT/'plan.json',p);return p

def worker(rank,workers,split='all',limit=None,keys=None,tracks=None,kind='interior'):
    sys.path.insert(0,str(ROOT/'scripts'))
    from prepare_paper_ttt import task,tree
    from motionttt.workflow import extractor_from_config,cache_from_config,configs_for_episode
    p=load_plan();rows=(p['train_diagnostic'] if split=='train' else p['development'] if split=='development' else p['train_diagnostic']+p['development'])[rank::workers]
    if limit:rows=rows[:limit]
    a=adapter();paths=ProjectPaths.load();cfg=json.loads((OLD/'frontend_provider_config.json').read_text());extractor=extractor_from_config(cfg,paths);proposals=cache_from_config(paths)
    parts=torch.tensor(json.loads((ROOT/'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'],device='cuda')
    for row in rows:
        for track in tracks or ['oracle_control','observed']:
            cells=(keys or CELLS) if track=='oracle_control' else (keys or ['same_matched_near'])
            for key in cells:
                for seed in SUPPORT_SEEDS:
                    actual_key=key if kind=='interior' else key+'-'+kind
                    dest=support_dir(row,actual_key,seed,track);dest.mkdir(parents=True,exist_ok=True)
                    with (dest/'preparation.lock').open('a+') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        receipt=dest/'receipt.json'
                        if receipt.exists():
                            old=json.loads(receipt.read_text());assert old['plan_sha256']==sha256_file(OUT/'plan.json');continue
                        start=time.perf_counter();meta={'labels_read':False,'plan_sha256':sha256_file(OUT/'plan.json'),'condition_id':row['job']['id'],'key':actual_key,'track':track,'seed':seed,'support_kind':kind}
                        if retained(row):write(receipt,dict(meta,status='unavailable',reason=row['reason'],seconds=time.perf_counter()-start));continue
                        ep,cache=original_inputs(row);raw=load_observation_bundle(row['job']['row']['observations']).to('cuda');context=ep.final_task.context
                        obs=dataclasses.replace(raw,uv=ep.targets.uv,confidence=ep.targets.confidence,reliable_visible=ep.O,features=context.features,feature_allowed=context.feature_allowed)
                        D=load_mask(Path(row['bank']).parent/'deployment.npz');settings=configs_for_episode(cfg,paths,obs)
                        try:
                            masks,selection=select_masks(obs,ep.O,parts,row['job'],row['metadata']['deployment'],key,seed,track,kind)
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
