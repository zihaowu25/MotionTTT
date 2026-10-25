"""Independent postflight and reports for the relative-Meta experiment; no automatic visual approval."""
import argparse,collections,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np,torch
import gem_meta_relative as e
OUT=e.OUT;rt=e.rt
def numerical():
    p=e.bound();assert e.read(OUT/'smoke.json')['complete']
    training={}
    for n,job in e.JOBS.items():
        folder=OUT/'training'/n;done=e.read(folder/'complete.json');cp=folder/'final.pt'
        assert done['complete'] and done['updates']==64 and done['final_sha']==rt.sha(cp)
        state=torch.load(cp,map_location='cpu',weights_only=False)
        assert state['basis'].shape==(1024,96) and torch.isfinite(state['basis']).all()
        assert len(state['rng'])==2 and state['optimizer']['state']
        events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
        good=[x for x in events if 'failure' not in x]
        assert len(good)==64 and [x['id'] for x in good]==p['schedules'][str(job['seed'])]
        diagnostics=[x['inner'][-1]['outer_diagnostics'] for x in good]
        training[n]=dict(checkpoint_sha=rt.sha(cp),updates=64,failures=len(events)-64,
          source_groups=len({next(r['job']['source_group'] for r in rt.rows('train') if r['job']['id']==x['id']) for x in good}),
          median_seconds=float(np.median([x['seconds'] for x in good])),elapsed_seconds=done['elapsed_seconds'],
          hinge_active=sum(x['hinge_active'] for x in diagnostics),
          average_clear_change_mm=float(np.mean([x['clear_change_m'] for x in diagnostics])*1000),
          singular_max=float(torch.linalg.svdvals(state['basis']).max()))
    checks=[]
    for n in e.METHODS:
        for ident in p['development_ids']:
            rec=e.read(OUT/'evaluation'/n/(ident+'.json'))
            if not rec.get('metrics'):checks.append(dict(name=n,id=ident,status=rec['status'],na_retained=True));continue
            path=OUT/'predictions'/n/ident/'body.npz'
            if n in e.JOBS:assert rec['labels_read'] is False and rt.sha(path)==rec['prediction']['prediction_sha256']
            with np.load(path) as z,np.load(e.OLD/'predictions/g0'/ident/'body.npz') as b:
                assert np.array_equal(z['root_world'],b['root_world']) and np.array_equal(z['frame_ids'],b['frame_ids'])
                for k in ['betas','body_pose','global_orient','transl','projected_uv']:assert np.isfinite(z[k]).all()
            assert all(np.isfinite(rec['metrics'][k]) for k in e.METRICS)
            checks.append(dict(name=n,id=ident,prediction_sha=rt.sha(path),root_exact=True))
    for seed in [11,29]:
        x=[json.loads(l)['id'] for l in (OUT/'training'/f'relative_v1_hv{seed}'/'events.jsonl').read_text().splitlines()]
        y=[json.loads(l)['id'] for l in (OUT/'training'/f'relative_v1_relative{seed}'/'events.jsonl').read_text().splitlines()]
        assert x==y
    exitcodes={q.name:e.read(q)['exit_code'] for q in (OUT/'processes').glob('*.exit.json')}
    assert exitcodes and all(v==0 for v in exitcodes.values())
    rt.write(OUT/'numerical_postflight.json',dict(complete=True,training=training,predictions=checks,count=len(checks),
      plan_sha=rt.sha(OUT/'plan.json'),summary_sha=rt.sha(OUT/'summary.json'),exitcodes=exitcodes,source_sha=rt.sha(__file__)))
    print('Numerical postflight',len(checks),flush=True)

def analyses():
    p=e.bound();rs=[e.read(OUT/'diagnostics/records'/(i+'.json')) for i in p['diagnostic_train_ids']]
    summary={}
    for n in rs[0]['values']:
        items=[r['values'][n] for r in rs]
        summary[n]=dict(cosine_medians={k:float(np.median([x['cosines'][k] for x in items])) for k in items[0]['cosines']},
          negative_counts={k:sum(x['cosines'][k]<0 for x in items) for k in items[0]['cosines']},
          norm_medians={k:float(np.median([x['norms'][k] for x in items])) for k in items[0]['norms']},
          conditions=len(items),source_groups=len({r['source'] for r in rs}))
    verify=[e.read(OUT/'diagnostics/verified_rms'/(i+'.json')) for i in p['diagnostic_train_ids']]
    matched={}
    for n in ['relative_v1_hv11','relative_v1_relative11']:
        ratios=[x['values'][n]['ratio_to_fixed'] for x in verify]
        ids=[i for i in p['matched_development_ids'] if e.read(OUT/'matched/evaluation'/n/(i+'.json')).get('metrics')]
        sources={}
        for i in ids:sources.setdefault(e.read(OUT/'evaluation/g0'/(i+'.json'))['source'],[]).append(i)
        metrics={}
        rng=np.random.default_rng(20261025)
        for k in e.METRICS:
            row={}
            for alias,base,method in [('vs_default',OUT,n),('vs_fixed',OUT,'fixed_visible')]:
                gains=np.array([np.mean([e.read(base/'evaluation'/method/(i+'.json'))['metrics'][k]-e.read(OUT/'matched/evaluation'/n/(i+'.json'))['metrics'][k] for i in group]) for src,group in sorted(sources.items())])
                boot=gains[rng.integers(len(gains),size=(10000,len(gains)))].mean(1)
                cases=np.array([e.read(base/'evaluation'/method/(i+'.json'))['metrics'][k]-e.read(OUT/'matched/evaluation'/n/(i+'.json'))['metrics'][k] for i in ids])
                row[alias]=dict(gain=float(gains.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                    source_wins=int((gains>.001).sum()),sources=len(gains),condition_wins=int((cases>.001).sum()),conditions=len(ids))
            metrics[k]=row
        for i in ids:
            rec=e.read(OUT/'matched/evaluation'/n/(i+'.json'));assert rec['labels_read'] is False
            path=OUT/'matched/predictions'/n/i/'body.npz';assert rt.sha(path)==rec['prediction']['prediction_sha256']
            with np.load(path) as z,np.load(e.OLD/'predictions/g0'/i/'body.npz') as b:
                assert np.array_equal(z['root_world'],b['root_world']) and np.array_equal(z['frame_ids'],b['frame_ids'])
                for key in ['betas','body_pose','global_orient','transl','projected_uv']:assert np.isfinite(z[key]).all()
        matched[n]=dict(metrics=metrics,verified_train_rms_ratio_median=float(np.median(ratios)),verified_ratio_of_medians=float(np.median([x['values'][n]['rms'] for x in verify])/e.read(OUT/'diagnostics/calibration.json')['median_rms']['fixed']),verified_ratio_range=[min(ratios),max(ratios)],
                         ids=ids,conditions=len(ids),sources=len(sources))
    rt.write(OUT/'diagnostics/summary.json',dict(gradient=summary,calibration=e.read(OUT/'diagnostics/calibration.json'),matched=matched,
       scope='Training diagnostic gradients only; 48-condition observed panel; global LR calibrated without evaluation labels'))

def decode():
    import cv2
    p=e.read(OUT/'visual/selection.json');rows=[];allmedia={}
    for ident in p['ids']:
        folder=OUT/'visual'/ident;m=e.read(folder/'manifest.json')
        if m.get('unavailable'):rows.append(dict(id=ident,unavailable=True));continue
        for q,h in m['media'].items():assert rt.sha(q)==h;allmedia[q]=h
        cap=cv2.VideoCapture(str(folder/'paired.mp4'));n=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame is not None and frame.size;n+=1
        cap.release();assert n==m['frames'];rows.append(dict(id=ident,frames=n,sha=rt.sha(folder/'paired.mp4')))
    rt.write(OUT/'visual/decode.json',dict(complete=True,selection_sha=rt.sha(OUT/'visual/selection.json'),videos=rows,media=allmedia,
        actual_visual_approval=False,continuous_playback=False))
    print('Decoded',len(rows),sum(x.get('frames',0) for x in rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['numerical','analyses','decode']);x=p.parse_args();globals()[x.action]()

