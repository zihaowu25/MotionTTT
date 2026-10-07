"""Finite observed-shuffle correction, separate outputs and process log."""
import json,os,time,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];import sys;sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from motionttt.motion_evidence.runtime import OUT,plan,write,sha256_file
lock=(OUT/'controls_v2.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);status=OUT/'controls_v2_status.json';state={'complete':False,'stage':'running','jobs':{},'source_sha256':sha256_file(ROOT/'scripts/motion_difference_controls_v2.py')};jobs=[]
def save():state['updated_unix']=time.time();write(status,state)
try:
    plan()
    for i in range(8):
        f=(OUT/'logs'/f'control_v2_{i}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT/'scripts')+os.pathsep+str(ROOT));p=subprocess.Popen([str(ROOT/'assets/environments/pilot/bin/python'),'-c',f'import motion_difference_controls_v2 as m;m.worker({i},8)'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT);jobs.append((i,p,f));state['jobs'][str(i)]={'pid':p.pid,'exit':None}
    save()
    while any(p.poll() is None for _,p,_ in jobs):
        for i,p,_ in jobs:
            if p.poll() is not None:
                state['jobs'][str(i)]['exit']=p.returncode
                if p.returncode:raise RuntimeError(f'worker {i} failed')
        save();time.sleep(5)
    for i,p,f in jobs:
        state['jobs'][str(i)]['exit']=p.returncode;f.close()
        if p.returncode:raise RuntimeError(f'worker {i} failed')
    state['complete']=True;state['stage']='predictions_complete_evaluation_pending';save()
except BaseException as e:
    for _,p,_ in jobs:
        if p.poll() is None:p.terminate()
    state['stage']='failed';state['error']={'type':type(e).__name__,'message':str(e)};save();raise
