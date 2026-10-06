"""Finite post-cost telemetry executor. Never overlaps isolated timing."""
import os,sys,json,time,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.expansion.common import *
PYTHON=ROOT/'assets/environments/pilot/bin/python'
handle=(OUT/'telemetry.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'complete':False,'stage':'waiting_for_completion_media_or_promotion','jobs':{},'executor_sha256':sha256_file(Path(__file__))};write(OUT/'telemetry.pid',os.getpid())
def save():
 state['updated']=time.time();write(OUT/'telemetry_status.json',state)
def group(module):
 state['stage']=module;save();jobs=[]
 for rank in range(8):
  key=module+'_'+str(rank);stream=(OUT/'logs'/(key+'.log')).open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
  p=subprocess.Popen([str(PYTHON),'-c',f'from motionttt.expansion.{module} import worker;worker({rank},8)'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);jobs.append((key,p,stream));state['jobs'][key]={'pid':p.pid,'exit':None};save()
 try:
  while any(p.poll() is None for _,p,_ in jobs):
   for key,p,_ in jobs:
    if p.poll() is not None:
     state['jobs'][key]['exit']=p.returncode
     if p.returncode:raise RuntimeError(key+' failed')
   save();time.sleep(5)
  for key,p,s in jobs:
   state['jobs'][key]['exit']=p.returncode;s.close()
   if p.returncode:raise RuntimeError(key+' failed')
 except BaseException:
  for _,p,_ in jobs:
   if p.poll() is None:p.terminate()
  raise
 save()
try:
 load_plan();save()
 while True:
  s=json.loads((OUT/'completion_status.json').read_text())
  if s.get('error'):raise RuntimeError('Completion executor failed')
  if s.get('negative_result_artifacts_ready') or s.get('stage')=='candidate_promoted_requires_conditional_training_stage':break
  time.sleep(5)
 group('trace_diagnostics');group('output_changes')
 from motionttt.expansion.output_changes import summarize
 state['records']=summarize();state['complete']=True;state['stage']='telemetry_complete';save()
except BaseException as exc:
 state['error']={'type':type(exc).__name__,'message':str(exc)};state['stage']='failed';save();raise
