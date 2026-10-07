"""Finite multi-GPU validation runner; no recurring scheduler."""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.motion_evidence.runtime import OUT,plan,write,sha256_file
PYTHON=ROOT/'assets/environments/pilot/bin/python'
OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stage=sys.argv[1] if len(sys.argv)>1 else 'primary'
state={'stage':'initializing','jobs':{},'complete':False,'executor_sha256':sha256_file(Path(__file__))}
status=OUT/(stage+'_status.json')
def save():state['updated_unix']=time.time();write(status,state)
def single(key,code):
    state['stage']=key;save();f=(OUT/'logs'/(key+'.log')).open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1');r=subprocess.run([str(PYTHON),'-c',code],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT);f.close();state['jobs'][key]={'exit':r.returncode};save()
    if r.returncode:raise RuntimeError(key+' failed')
def group(key,module,function,argument=None):
    state['stage']=key;save();jobs=[]
    for i in range(8):
        code=f'from motionttt.motion_evidence.{module} import {function};{function}('+ (repr(argument)+',' if argument is not None else '')+f'{i},8)'
        f=(OUT/'logs'/f'{key}_{i}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1');p=subprocess.Popen([str(PYTHON),'-c',code],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT);jobs.append((i,p,f));state['jobs'][f'{key}_{i}']={'pid':p.pid,'exit':None}
    save()
    try:
        while any(p.poll() is None for _,p,_ in jobs):
            for i,p,_ in jobs:
                if p.poll() is not None:
                    state['jobs'][f'{key}_{i}']['exit']=p.returncode
                    if p.returncode:raise RuntimeError(f'{key}_{i} failed')
            save();time.sleep(5)
        for i,p,f in jobs:
            state['jobs'][f'{key}_{i}']['exit']=p.returncode;f.close()
            if p.returncode:raise RuntimeError(f'{key}_{i} failed')
    except BaseException:
        for _,p,_ in jobs:
            if p.poll() is None:p.terminate()
        raise
    save()
try:
    (OUT/'logs').mkdir(exist_ok=True);plan(create=True);save()
    if stage=='primary':
        single('engineering', 'from motionttt.motion_evidence.engineering import verify;verify()')
        group('calibration','runtime','calibration_worker')
        single('calibration_summary','from motionttt.motion_evidence.runtime import summarize_calibration;summarize_calibration()')
        group('training_diagnostic','runtime','inference_worker','train')
        single('lock_rates','from motionttt.motion_evidence.offline import lock_rates;lock_rates()')
        group('development','runtime','inference_worker','development')
        single('development_summary','from motionttt.motion_evidence.offline import summarize_development;summarize_development()')
        group('static_geometry','geometry','worker')
        single('geometry_contacts','from motionttt.motion_evidence.geometry import contacts;contacts()')
        state['stage']='numerical_primary_complete_geometry_requires_actual_image_review';state['complete']=True
    elif stage=='geometry':
        review=json.loads((OUT/'geometry_visual_review.json').read_text());assert review['actual_image_inspection'] and review['approved']
        group('geometry_inference','runtime','inference_worker','geometry');single('geometry_evaluation','from motionttt.motion_evidence.offline import evaluate;evaluate("geometry")');state['stage']='geometry_numeric_complete';state['complete']=True
    else:raise ValueError(stage)
    save()
except BaseException as e:
    state['stage']='failed';state['error']={'type':type(e).__name__,'message':str(e)};save();raise
