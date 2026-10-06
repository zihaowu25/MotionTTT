"""Finite completion executor: cost, fixed gates, auxiliary meshes and media.
Conditional expansion training and actual visual review remain explicit stages.
"""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.expansion.common import *
PYTHON=ROOT/'assets/environments/pilot/bin/python'
handle=(OUT/'completion.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'complete':False,'jobs':{},'started':time.time(),'executor_sha256':sha256_file(Path(__file__))};write(OUT/'completion.pid',os.getpid())
def save(stage=None):
    if stage:state['stage']=stage;print(stage,flush=True)
    state['updated']=time.time();write(OUT/'completion_status.json',state)
def group(stage,module,function='worker'):
    save(stage);jobs=[]
    for rank in range(8):
        key=f'{stage}_{rank}';stream=(OUT/'logs'/f'{key}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        proc=subprocess.Popen([str(PYTHON),'-c',f'from motionttt.expansion.{module} import {function}; {function}({rank},8)'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);jobs.append((key,proc,stream));state['jobs'][key]={'pid':proc.pid,'gpu':rank,'exit':None,'log':str(stream.name)}
    try:
        while any(proc.poll() is None for _,proc,_ in jobs):
            for key,proc,_ in jobs:
                if proc.poll() is not None:
                    state['jobs'][key]['exit']=proc.returncode
                    if proc.returncode:raise RuntimeError(key+' failed')
            save();time.sleep(5)
        for key,proc,stream in jobs:
            state['jobs'][key]['exit']=proc.returncode;stream.close()
            if proc.returncode:raise RuntimeError(key+' failed')
        save()
    except BaseException:
        for _,proc,_ in jobs:
            if proc.poll() is None:proc.terminate()
        raise

def call(stage,code):
    save(stage)
    with (OUT/'logs'/f'{stage}.log').open('a') as stream:
        result=subprocess.run([str(PYTHON),'-c',code],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2'),stdout=stream,stderr=subprocess.STDOUT)
    state['jobs'][stage]={'exit':result.returncode};save()
    if result.returncode:raise RuntimeError(stage+' failed')
try:
    load_plan();save('waiting_for_stability_executor')
    while True:
        follow=json.loads((OUT/'followup_status.json').read_text())
        if follow.get('error'):raise RuntimeError('Follow-up executor failed')
        if follow.get('mechanism_and_stability_complete'):break
        time.sleep(5)
    save('waiting_for_isolated_eight_GPU_cost_profile')
    while True:
        query=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        if len(query.stdout.splitlines())==8 and all(float(s.strip())<1000 for s in query.stdout.splitlines()):break
        time.sleep(10)
    group('isolated_cost_profile','cost_profile')
    call('fixed_final_gates','from motionttt.expansion.cost_profile import summarize; summarize(); from motionttt.expansion.final_selection import summarize; summarize()')
    final=json.loads((OUT/'E3/final_selection.json').read_text())
    if final['training_required']:
        state['promoted']=final['promoted'];save('candidate_promoted_requires_conditional_training_stage')
    else:
        state['training_skipped_reason']='No predeclared engineering gate passed; negative-result branch'
        group('full_body_conversion','body','export')
        call('full_body_offline_metrics','from motionttt.expansion.body import evaluate; evaluate()')
        group('paired_visual_media','visual')
        call('visual_export_index','from motionttt.expansion.visual import summarize; summarize(); from motionttt.expansion.audit import verify; verify()')
        state['negative_result_artifacts_ready']=True;save('awaiting_actual_visual_audit_and_report')
except BaseException as exc:
    state['error']={'type':type(exc).__name__,'message':str(exc)};save('failed');raise
