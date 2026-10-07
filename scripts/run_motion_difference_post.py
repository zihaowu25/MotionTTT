"""One finite post-validation process; waits for the preceding finite executor."""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from motionttt.motion_evidence.runtime import OUT,plan,write,sha256_file
PYTHON=ROOT/'assets/environments/pilot/bin/python';lock=(OUT/'post.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'complete':False,'jobs':{},'source_sha256':sha256_file(Path(__file__))};status=OUT/'post_status.json'
def save():state['updated_unix']=time.time();write(status,state)
def task(key,code,workers=1):
    state['stage']=key;save();jobs=[]
    for rank in range(workers):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT/'scripts')+os.pathsep+str(ROOT));f=(OUT/'logs'/f'post_{key}_{rank}.log').open('a');command=code.replace('RANK',str(rank)).replace('WORKERS',str(workers));p=subprocess.Popen([str(PYTHON),'-c',command],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);jobs.append((rank,p,f));state['jobs'][f'{key}_{rank}']={'pid':p.pid,'exit':None}
    save()
    try:
        while any(p.poll() is None for _,p,_ in jobs):
            for rank,p,_ in jobs:
                if p.poll() is not None:
                    state['jobs'][f'{key}_{rank}']['exit']=p.returncode
                    if p.returncode:raise RuntimeError(f'{key}_{rank} failed')
            save();time.sleep(5)
        for rank,p,f in jobs:
            state['jobs'][f'{key}_{rank}']['exit']=p.returncode;f.close()
            if p.returncode:raise RuntimeError(f'{key}_{rank} failed')
    except BaseException:
        for _,p,_ in jobs:
            if p.poll() is None:p.terminate()
        raise
    save()
try:
    plan();state['stage']='waiting_primary';save()
    while True:
        primary=json.loads((OUT/'primary_status.json').read_text())
        if primary['stage']=='failed':raise RuntimeError('Primary failed: '+str(primary.get('error')))
        if primary['complete']:break
        time.sleep(5)
    task('paired_basis','import motion_difference_compare as m;m.summarize()')
    task('directions','import motion_difference_directions as m;m.worker(RANK,WORKERS)',8)
    task('directions_summary','import motion_difference_directions as m;m.summarize()')
    task('body_setup','import motion_difference_assets as m;m.setup()')
    task('body_export','import motion_difference_assets as m;m.export(RANK,WORKERS)',8)
    task('body_evaluate','import motion_difference_assets as m;m.evaluate()')
    task('visual','import motion_difference_visual as m;m.worker(RANK,WORKERS)',8)
    task('visual_summary','import motion_difference_visual as m;m.summarize()')
    task('cost','import motion_difference_cost as m;m.worker(RANK,WORKERS)',8)
    task('cost_summary','import motion_difference_cost as m;m.summarize()')
    state['stage']='numerical_evidence_complete_manual_visual_review_pending';state['complete']=True;save()
except BaseException as e:
    state['stage']='failed';state['error']={'type':type(e).__name__,'message':str(e)};save();raise
