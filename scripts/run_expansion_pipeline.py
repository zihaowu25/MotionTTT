"""Finite parallel expansion runner. Manual visual release is never forged."""
import os,time,json,subprocess,fcntl,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT)]
from motionttt.expansion.common import OUT,write,load_plan
PYTHON=ROOT/'assets/environments/pilot/bin/python';CLI=ROOT/'scripts/run_expansion.py'
OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'version':'ttt_expansion_v1','complete':False,'jobs':{},'stage':'starting','started':time.time()};write(OUT/'controller.pid',os.getpid());load_plan()

def save(stage=None):
 if stage:state['stage']=stage;print('STAGE',stage,flush=True)
 state['updated']=time.time();write(OUT/'status.json',state)
def spawn(name,args,gpu):
 log=(OUT/'logs'/f'{name}.log');log.parent.mkdir(parents=True,exist_ok=True);stream=log.open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
 process=subprocess.Popen([str(PYTHON),str(CLI),*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);state['jobs'][name]={'pid':process.pid,'gpu':gpu,'args':args,'log':str(log),'exit':None,'started':time.time()};save();return name,process,stream

def wait_group(jobs,stage):
 save(stage)
 while True:
  pending=[]
  for name,process,stream in jobs:
   if state['jobs'][name]['exit'] is not None:continue
   exit=process.poll()
   if exit is None:pending.append(name)
   else:
    state['jobs'][name].update(exit=exit,ended=time.time());stream.close();save();print('EXIT',name,exit,flush=True)
    if exit!=0:raise RuntimeError('Job failed: '+name)
  if not pending:return
  time.sleep(5)
def call(name,code):
 log=OUT/'logs'/f'{name}.log'
 with log.open('a') as stream:
  exit=subprocess.run([str(PYTHON),'-c',code],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT).returncode
 state['jobs'][name]={'exit':exit,'log':str(log)};save();print('EXIT',name,exit,flush=True)
 if exit:raise RuntimeError(name)
try:
 prep=[spawn(f'prepare_{r}',['prepare','--rank',str(r),'--workers','8'],r) for r in range(8)]
 cal=[spawn(f'calibrate_{r}',['calibrate','--rank',str(r),'--workers','4'],r+4) for r in range(4)]
 wait_group(cal,'calibration_and_support_preparation')
 call('calibration_summary','from motionttt.expansion.experiment import summarize_calibration; summarize_calibration()')
 train=[spawn(f'E2_train_{r}',['predict','--stage','E2_train','--rank',str(r),'--workers','4'],r+4) for r in range(4)]
 wait_group(train,'train_diagnostic_and_support_preparation')
 call('lock_learning_rates','from motionttt.expansion.evaluate import lock_rates; lock_rates()')
 controls=[spawn(f'controls_{r}',['predict','--stage','controls','--rank',str(r),'--workers','4'],r+4) for r in range(4)]
 wait_group(controls,'development_controls_and_support_preparation')
 dev=[spawn(f'E2_development_{r}',['predict','--stage','E2_development','--rank',str(r),'--workers','4'],r+4) for r in range(4)]
 wait_group(dev,'development_capacity_and_support_preparation')
 call('E2_metrics',"from motionttt.expansion.evaluate import evaluate; evaluate('development','E2_')")
 wait_group(prep,'waiting_for_support_preparation')
 call('support_contact_export','from motionttt.expansion.review import export; export()')
 save('awaiting_actual_input_visual_review')
 while not (OUT/'input_visual_audit/review.json').exists():time.sleep(5)
 e1=[spawn(f'E1_{r}',['predict','--stage','E1','--rank',str(r),'--workers','8'],r) for r in range(8)]
 wait_group(e1,'development_support_inference')
 call('E1_metrics',"from motionttt.expansion.evaluate import evaluate; evaluate('development','E1_')")
 save('mechanism_metrics_ready_for_selection');state['mechanism_stages_complete']=True;save()
except BaseException as exc:
 state['error']={'type':type(exc).__name__,'message':str(exc)};save('failed')
 # Do not leave unrelated sibling jobs computing after a concrete stage error.
 for group_name in ['cal','train','controls','dev','prep','e1']:
  for name,process,stream in locals().get(group_name,[]):
   if process.poll() is None:process.terminate()
 raise
