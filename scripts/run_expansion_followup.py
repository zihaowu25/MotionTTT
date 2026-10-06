"""Finite follow-up stage executor. Stops at actual visual review gates.
No periodic scheduler is installed; one lock protects this process.
"""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT)]
from motionttt.expansion.common import *
PYTHON=ROOT/'assets/environments/pilot/bin/python'
handle=(OUT/'followup.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'complete':False,'jobs':{},'stage':'waiting_for_mechanism_controller','started':time.time()};write(OUT/'followup.pid',os.getpid())

def save(stage=None):
 if stage:state['stage']=stage;print(stage,flush=True)
 state['updated']=time.time();write(OUT/'followup_status.json',state)
def group(name,module,function='worker',argument_tail=''):
 jobs=[];save(name)
 for rank in range(8):
  key=f'{name}_{rank}';stream=(OUT/'logs'/f'{key}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
  code=f'from motionttt.expansion.{module} import {function}; {function}({rank},8{argument_tail})';proc=subprocess.Popen([str(PYTHON),'-c',code],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);jobs.append((key,proc,stream));state['jobs'][key]={'pid':proc.pid,'exit':None,'gpu':rank,'log':str(stream.name)}
 save()
 try:
  while any(proc.poll() is None for _,proc,_ in jobs):
   for key,proc,stream in jobs:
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

def call(name,code):
 with (OUT/'logs'/f'{name}.log').open('a') as stream:
  exit=subprocess.run([str(PYTHON),'-c',code],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT).returncode
 state['jobs'][name]={'exit':exit};save()
 if exit:raise RuntimeError(name+' failed')

def review_gate(subdirectory):
 save('awaiting_actual_review_'+subdirectory)
 while not (OUT/subdirectory/'review.json').exists():time.sleep(5)
 r=json.loads((OUT/subdirectory/'review.json').read_text());assert r['approved'] and r['actual_image_inspection'] and r['plan_sha256']==sha256_file(OUT/'plan.json') and r['export_sha256']==sha256_file(OUT/subdirectory/'export.json')
 # Every exported sheet must be individually bound by the actual reviewer.
 export=json.loads((OUT/subdirectory/'export.json').read_text())
 actual=r['sheet_sha256'];assert set(actual)=={x['sha256'] for x in export['sheets'] if 'path' in x}
 for x in export['sheets']:
  if 'path' in x:assert sha256_file(x['path'])==x['sha256']

try:
 load_plan();save()
 while True:
  s=json.loads((OUT/'status.json').read_text())
  if s.get('error'):raise RuntimeError('Mechanism controller failed')
  if s.get('mechanism_stages_complete'):break
  time.sleep(5)
 while True:
  s=json.loads((OUT/'observed_v2_status.json').read_text())
  if s.get('error'):raise RuntimeError('Observed preparation failed')
  if s.get('complete'):break
  time.sleep(5)
 review_gate('observed_v2_audit')
 group('observed_v2_inference','observed_experiment')
 group('response_verification','calibration_check')
 call('response_verification_summary','from motionttt.expansion.calibration_check import summarize; summarize()')
 group('native_sampling_controls','controls_extra')
 group('offline_directions','diagnostics')
 group('target_count_balancing','balanced',function='run_worker')
 call('mechanism_summary',"from motionttt.expansion.evaluate import evaluate; evaluate(); from motionttt.expansion.factorial import analyze; analyze(); from motionttt.expansion.selection import summarize; summarize(); from motionttt.expansion.stability import lock; lock()")
 group('trend_preparation','stability',function='prepare_worker')
 call('trend_sheet_export',"from motionttt.expansion.stability import lock; p=lock(); from motionttt.expansion.review import export; key=p['best_mechanism_policy']; export(tracks=['observed_e3'],keys=[key,key+'-continuation',key+'-wholebody'],subdirectory='E3/input_visual_audit')")
 review_gate('E3/input_visual_audit')
 group('stability_inference','stability')
 call('E3_metrics',"from motionttt.expansion.evaluate import evaluate; evaluate()")
 save('E3_complete_requires_final_selection_and_visual_acceptance');state['mechanism_and_stability_complete']=True;save()
except BaseException as exc:
 state['error']={'type':type(exc).__name__,'message':str(exc)};save('failed');raise
