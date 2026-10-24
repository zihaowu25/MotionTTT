"""Check all sealed development/external predictions independently of evaluation."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_stability_confirmation as trial
from motionttt.experiments.gem import external as old

def development():
    p=trial.bound_plan();checked=0;fail=0;fallback=0;count={}
    for name in trial.CONFIGS:
        records=[]
        for ident in p['evaluation_ids']:
            r=trial.read(trial.OUT/'inference'/name/(ident+'.json'));e=trial.read(trial.OUT/'evaluation'/name/(ident+'.json'))
            assert r['labels_read'] is False and e['labels_read'] is False
            assert r['binding']==e['binding'] and r['binding']['plan_sha']==trial.rt.sha(trial.OUT/'plan.json')
            if r['status']=='input_failure':assert e['status']=='input_failure';fail+=1;continue
            assert e['labels_loaded_for_offline_evaluation'] is True
            f=trial.OUT/'predictions'/name/ident/'body.npz';assert trial.rt.sha(f)==r['prediction']['prediction_sha256']
            assert e['prediction']['prediction_sha256']==r['prediction']['prediction_sha256']
            with np.load(f) as z,np.load(trial.rt.OUT/'predictions/g0'/ident/'body.npz') as b:
                assert np.array_equal(z['root_world'],b['root_world'])
                assert np.array_equal(z['frame_ids'],b['frame_ids'])
                assert all(np.isfinite(z[k]).all() for k in z.files)
            assert all(e['metrics'][k] is not None and np.isfinite(e['metrics'][k]) for k in trial.METRICS)
            fallback+=r['fallback'] is not None;checked+=1;records.append(r)
        count[name]=len(records)
    return dict(valid_predictions=checked,input_failures=fail,fallbacks=fallback,per_method_valid=count)


def external():
    import gem_stability_external as ext
    p=ext.bound();valid=fail=fallback=0;tracks={}
    for name in trial.CONFIGS:
        for j in p['jobs']:
            folder=ext.OUT/'predictions'/j['track']/name/j['id'];r=trial.read(folder/'receipt.json');e=trial.read(ext.OUT/'evaluation'/j['track']/name/(j['id']+'.json'))
            assert r['labels_read'] is False and r['complete']
            assert e['prediction_receipt_sha256']==trial.rt.sha(folder/'receipt.json')
            if r['status'] in ['input_failure','numerical_failure']:
                assert e['metrics'] is None;fail+=1;continue
            assert trial.rt.sha(folder/'body.npz')==r['prediction_sha256']
            with np.load(folder/'body.npz') as z,np.load(old.EXTERNAL/'predictions'/j['track']/'g0'/j['id']/'body.npz') as b:
                assert np.array_equal(z['root_world'],b['root_world'])
                assert np.array_equal(z['frame_ids'],b['frame_ids'])
                assert all(np.isfinite(z[k]).all() for k in z.files)
            assert all(v is None or np.isfinite(v) for v in e['metrics'].values())
            fallback+=r['status']=='fallback';valid+=1;tracks[j['track']]=tracks.get(j['track'],0)+1
    return dict(valid_predictions=valid,NA=fail,fallbacks=fallback,tracks=tracks)

if __name__=='__main__':
    out=dict(development=development(),external=external(),plan_sha=trial.rt.sha(trial.OUT/'plan.json'),complete=True,
        labels_read_during_inference=False,roots_exact=True)
    for directory in [trial.OUT,trial.OUT/'external_emdb']:
        records=[trial.read(p) for p in (directory/'processes').glob('*.json')]
        assert len(records)==32 and all(r['exit_code']==0 for r in records)
    trial.rt.write(trial.OUT/'numerical_postflight.json',out);print(json.dumps(out),flush=True)
