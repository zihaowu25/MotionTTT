"""External confirmation using immutable, audited EMDB inputs; no online labels."""
import argparse,gc,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import gem_stability_confirmation as trial
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem import external as old
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import AdaptationFailure,adapt_episode
OUT=trial.OUT/'external_emdb'

def plan():
    p=trial.bound_plan();old.verify_input_review();jobs=old.jobs()
    sources={str(Path(__file__).relative_to(ROOT)):rt.sha(__file__)}
    for name in ['external.py','external_evaluation.py']:
        f=ROOT/'motionttt/experiments/gem'/name;sources[str(f.relative_to(ROOT))]=rt.sha(f)
    value=dict(version='gem_stability_external_v2',development_plan_sha=rt.sha(trial.OUT/'plan.json'),
        source_sha=rt.sha(__file__),sources=sources,old_external_plan_sha=rt.sha(old.EXTERNAL/'plan.json'),
        old_input_review_sha=rt.sha(old.EXTERNAL/'input_audit/review.json'),jobs=jobs,
        configurations=trial.CONFIGS,cap_weight_norm=p['cap_weight_norm'],
        evaluation='All 210 known-camera chunks and 17 complete sequences; common frames, subject grouped intervals',
        natural_occlusion_labels=False,observed_external_before=True,
        selection='Locked same settings as full development; no external hyperparameter tuning',
        reference='Reuse frozen original G0 and original fixed-basis evaluations; no postprocessing')
    f=OUT/'plan.json'
    if f.exists():assert trial.read(f)==value
    else:rt.write(f,value)
    print('external sealed',len(jobs),rt.sha(f),flush=True)


def bound():
    trial.bound_plan();p=trial.read(OUT/'plan.json')
    for f,h in p['sources'].items():assert rt.sha(ROOT/f)==h
    assert p['development_plan_sha']==rt.sha(trial.OUT/'plan.json')
    assert p['old_external_plan_sha']==rt.sha(old.EXTERNAL/'plan.json')
    assert p['old_input_review_sha']==rt.sha(old.EXTERNAL/'input_audit/review.json')
    return p


def infer(name,rank,workers):
    rt.precision();p=bound();c=trial.CONFIGS[name]
    adapter=trial.historical.previous.Adapter(rt.config(),c['visible_weight'])
    if c['basis']=='meta':
        state=torch.load(trial.META/'training/coverage_visible/final.pt',map_location='cpu',weights_only=False)
        adapter.basis=state['basis'].cuda()
    cfg=trial.read(rt.OUT/'protocol/online.json')
    with forbid_labels():
        for job in p['jobs'][rank::workers]:
            folder=OUT/'predictions'/job['track']/name/job['id'];dest=folder/'receipt.json'
            binding=dict(plan_sha=rt.sha(OUT/'plan.json'),config=c,checkpoint_sha=trial.bound_plan()['meta_checkpoint_sha'] if c['basis']=='meta' else None)
            if dest.exists():
                rec=trial.read(dest);assert rec['experiment_binding']==binding
                if rec['status'] in ['ready','fallback']:assert rt.sha(folder/'body.npz')==rec['prediction_sha256']
                continue
            start=time.monotonic();ep,inp=old.load_input(job);trace=[];failure=None
            common=dict(id=job['id'],track=job['track'],sequence=job['sequence'],model=name,complete=True,
                labels_read=False,experiment_binding=binding,input_receipt_sha256=rt.sha(old.EXTERNAL/'inputs'/job['track']/job['id']/'receipt.json'))
            if ep is None:
                rt.write(dest,dict(**common,status='input_failure',reason=inp.get('reason'),seconds=time.monotonic()-start,peak_gib=0.));continue
            base=old.EXTERNAL/'predictions'/job['track']/'g0'/job['id']/'body.npz'
            if not base.exists():
                rt.write(dest,dict(**common,status='numerical_failure',reason='No original frozen comparator',seconds=time.monotonic()-start,peak_gib=0.));continue
            torch.cuda.reset_peak_memory_stats()
            try:
                if c['cap'] is None:weight,trace=adapt_episode(adapter,ep,cfg)
                else:weight,trace=trial.capped_update(adapter,ep,cfg,p['cap_weight_norm'])
                with torch.no_grad():pred=adapter.reconstruct(ep['final'],weight)
                if not all(torch.isfinite(x).all() for x in pred['parameters'].values()):raise AdaptationFailure('Nonfinite output')
            except (AdaptationFailure,torch.cuda.OutOfMemoryError) as exc:
                failure=str(exc);exc.__traceback__=None;gc.collect();torch.cuda.empty_cache()
                with torch.no_grad():pred=adapter.reconstruct(ep['final'],None)
            with np.load(base,allow_pickle=False) as z:
                assert np.array_equal(z['frame_ids'],ep['frame_ids'].numpy())
                canonical=z['root_world'].copy()
            delta=float(np.abs(pred['root_world'].cpu().numpy()-canonical).max());assert delta<=1e-6
            vals={k:v.detach().cpu().numpy() for k,v in pred['parameters'].items()}
            vals.update(root_world=canonical,projected_uv=pred['uv'].detach().cpu().numpy(),frame_ids=ep['frame_ids'].numpy(),timestamps=ep['timestamps'].numpy())
            assert all(np.isfinite(v).all() for v in vals.values())
            folder.mkdir(parents=True,exist_ok=True);body=folder/'body.npz';tmp=body.with_suffix('.partial')
            with tmp.open('wb') as stream:np.savez_compressed(stream,**vals)
            tmp.replace(body)
            rt.write(dest,dict(**common,status='fallback' if failure else 'ready',fallback_reason=failure,
                prediction_sha256=rt.sha(body),trace=trace,seconds=time.monotonic()-start,
                peak_gib=torch.cuda.max_memory_allocated()/1024**3,root_roundoff_m=delta))
            print(name,job['track'],job['id'],round(time.monotonic()-start,2),failure,flush=True)
            del pred,ep;gc.collect()
    adapter.close();rt.write(OUT/'workers'/f'infer_{name}_{rank}.json',dict(complete=True,plan_sha=rt.sha(OUT/'plan.json')))


def evaluate(name,rank,workers):
    bound()
    from motionttt.experiments.gem import external_evaluation as evaluation
    evaluation.EXTERNAL=OUT
    evaluation.evaluate(name,rank,workers)
    rt.write(OUT/'workers'/f'evaluate_{name}_{rank}.json',dict(complete=True,plan_sha=rt.sha(OUT/'plan.json')))


def summarize():
    p=bound();result={}
    for track in ['known_chunks','known_full']:
        selected=[j for j in p['jobs'] if j['track']==track];records={};names=['G0','old_fixed',*trial.CONFIGS]
        for j in selected:
            records[j['id']]={}
            for name in names:
                source=old.EXTERNAL if name in ['G0','old_fixed'] else OUT
                method={'G0':'g0','old_fixed':'fixed'}.get(name,name)
                records[j['id']][name]=trial.read(source/'evaluation'/track/method/(j['id']+'.json'))
        valid=[i for i in records if all(records[i][n].get('metrics') is not None for n in names)]
        subjects=sorted({records[i]['G0']['subject'] for i in valid});seqs=sorted({records[i]['G0']['sequence'] for i in valid})
        summary={};rng=np.random.default_rng(20261024)
        for name in names:
            metrics={}
            for key in ['MVE_mm','MPJPE_mm','PA_MVE_mm','PA_MPJPE_mm','AccelError_mm_s2','Jerk_m_s3']:
                weight='acceleration_frames' if key=='AccelError_mm_s2' else 'jerk_frames' if key=='Jerk_m_s3' else 'valid_frames'
                ids=[i for i in valid if all(records[i][n]['metrics'].get(key) is not None and records[i][n].get(weight,0)>0 for n in names)]
                means=lambda ids,n:float(np.average([records[i][n]['metrics'][key] for i in ids],weights=[records[i][n][weight] for i in ids]))
                st=dict(frame_weighted_mean=means(ids,name))
                for ref in ['G0','old_fixed','fixed_visible','meta_visible','fixed_capw']:
                    gains=np.array([means([i for i in ids if records[i][name]['subject']==s],ref)-means([i for i in ids if records[i][name]['subject']==s],name) for s in subjects])
                    boot=gains[rng.integers(len(gains),size=(10000,len(gains)))].mean(1)
                    st[ref+'_subject_equal_gain']=float(gains.mean());st[ref+'_ci95']=np.percentile(boot,[2.5,97.5]).tolist();st[ref+'_subject_wins']=int((gains>.001).sum())
                changes=np.array([records[i][name]['metrics'][key]-records[i]['G0']['metrics'][key] for i in ids])
                st.update(condition_wins=int((changes<-.001).sum()),degradation_gt5=int((changes>5).sum()),
                    p95_degradation=float(np.percentile(changes,95)),worst_degradation=float(changes.max()),
                    worst_ids=sorted(ids,key=lambda i:records[i][name]['metrics'][key]-records[i]['G0']['metrics'][key],reverse=True)[:3])
                metrics[key]=st
            summary[name]=dict(metrics=metrics,valid_jobs=len(valid),total_jobs=len(selected),subjects=len(subjects),sequences=len(seqs),
                valid_frames=sum(records[i][name]['valid_frames'] for i in valid),NA=sum(records[i][name].get('metrics') is None for i in records),
                fallback=sum(records[i][name]['status']=='fallback' for i in records))
        result[track]=dict(results=summary,paired_records=records,common_ids=valid,NA_ids=sorted(set(records)-set(valid)))
    rt.write(OUT/'summary.json',dict(plan_sha=rt.sha(OUT/'plan.json'),tracks=result,
        observed_external=True,known_camera=True,official_benchmark=False,natural_occlusion_error_available=False))
    print(json.dumps({t:{n:round(x['metrics']['MVE_mm']['frame_weighted_mean'],4) for n,x in d['results'].items()} for t,d in result.items()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','infer','evaluate','summarize']);p.add_argument('--name',choices=trial.CONFIGS,default='fixed_visible');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.stage=='plan':plan()
    elif a.stage=='summarize':summarize()
    else:globals()[a.stage](a.name,a.rank,a.workers)
