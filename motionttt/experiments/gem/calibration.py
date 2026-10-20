"""Learning rate calibration uses only preselected training sources."""
import json,time,math
import torch
import numpy as np
from .runtime import ROOT,OUT,config,rows,load_episode,write,digest,precision,sha
from .offline import Geometry,Labels,outer_loss
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure


def selected():
    groups={}
    for row in rows('train'):
        groups.setdefault(row['job']['source_group'],[]).append(row)
    result=[]
    for source in sorted(groups,key=digest)[:12]:
        clips={}
        for r in groups[source]:clips.setdefault(r['job']['row']['candidate_id'],[]).append(r)
        for clip in sorted(clips,key=digest)[:2]:
            result+=sorted(clips[clip],key=lambda r:digest(r['job']['id']))[:2]
    return result


def run(rank=0,workers=1):
    precision();a=GEMAdapter(config());geometry=Geometry();labels=Labels(geometry)
    grid=[.0001,.0003,.001,.003,.01,.03]
    chosen=selected();write(OUT/'calibration/selection.json',dict(ids=[r['job']['id'] for r in chosen],
        sources=12,maximum_conditions=48,learning_rates=grid,modes=['similarity','full2d'],
        criterion='train-only source-weighted hidden PVE, fixed final third step; calibrate each objective equally'))
    for row in chosen[rank::workers]:
        path=OUT/'calibration/records'/f"{row['job']['id']}.json"
        dependency=['motionttt/experiments/gem/calibration.py','motionttt/experiments/gem/offline.py','motionttt/experiments/gem/runtime.py',
            'motionttt/backbones/gem/adapter.py','motionttt/ttt/episodic.py','motionttt/ttt/objectives.py',
            'motionttt/ttt/fast_weights.py','configs/backbones/gem.json']
        binding=dict(sources={p:sha(ROOT/p) for p in dependency},geometry=geometry.binding,
            input_receipt_sha256=sha(OUT/'inputs'/row['job']['id']/'receipt.json'))
        if path.exists():
            if json.loads(path.read_text()).get('binding')!=binding:raise ValueError('Calibration resume source/input differs')
            continue
        episode,receipt=load_episode(row);records=[]
        if episode is None or not episode['supports']:
            write(path,dict(id=row['job']['id'],status='unavailable',binding=binding));continue
        label=labels.load(row,episode,training=True)
        if not label['hidden'].any():
            write(path,dict(id=row['job']['id'],status='unavailable',binding=binding,reason='Training hidden 3D objective undefined'));continue
        with torch.no_grad():
            base=a.reconstruct(episode['final'],None,full=True)
            baseline=float(outer_loss(base,label,geometry))
        if not math.isfinite(baseline):
            write(path,dict(id=row['job']['id'],status='unavailable',binding=binding,reason='Nonfinite frozen training diagnostic'));continue
        for mode,rate in [(mode,rate) for mode in ['similarity','full2d'] for rate in grid]:
            cfg=dict(inner_steps=3,inner_lr=rate,inner_clip=None,loss_mode=mode)
            begin=time.monotonic()
            try:
                w,trace=adapt_episode(a,episode,cfg)
                with torch.no_grad():
                    pred=a.reconstruct(episode['final'],w,full=True)
                    loss=float(outer_loss(pred,label,geometry));rms=float((pred['uv']-base['uv']).square().mean().sqrt())
                if not math.isfinite(loss) or not math.isfinite(rms):raise AdaptationFailure('Nonfinite training diagnostic output')
                records.append(dict(mode=mode,lr=rate,pve_m=loss,output_rms_px=rms,trace=trace,seconds=time.monotonic()-begin))
            except AdaptationFailure as exc:records.append(dict(mode=mode,lr=rate,pve_m=baseline,fallback=str(exc)))
        write(path,dict(id=row['job']['id'],source=row['job']['source_group'],status='complete',binding=binding,baseline_m=baseline,records=records))
        print('calibrated',row['job']['id'],flush=True)
    a.close()


def finalize():
    grid=json.loads((OUT/'calibration/selection.json').read_text())['learning_rates']
    records=[json.loads(p.read_text()) for p in (OUT/'calibration/records').glob('*.json')]
    ready=[x for x in records if x['status']=='complete']
    expected=selected()
    if len(records)!=len(expected) or not ready:raise ValueError('Calibration shards are incomplete')
    sources=sorted({r['source'] for r in ready});means={};best={}
    for mode in ['similarity','full2d']:
        means[mode]={rate:float(np.mean([np.mean([next(x['pve_m'] for x in r['records'] if x['lr']==rate and x['mode']==mode)
            for r in ready if r['source']==source]) for source in sources])) for rate in grid}
        best[mode]=min(grid,key=lambda rate:(means[mode][rate],rate))
    cfg=dict(inner_steps=3,inner_lr=best['similarity'],direct_inner_lr=best['full2d'],inner_clip=None,loss_mode='similarity',supports=2,
             reset_per_video=True,selection='fixed final step',sampling_steps=50)
    cfg['meta_precision']=json.loads((OUT/'protocol/training_precision.json').read_text())['chosen']
    cfg['observation_view']='finite_in_frame_supervision_v2; native conditions unchanged'
    write(OUT/'protocol/online.json',cfg)
    write(OUT/'calibration/summary.json',dict(complete=True,total=len(records),usable=len(ready),means=means,chosen=best,labels='train only'))
