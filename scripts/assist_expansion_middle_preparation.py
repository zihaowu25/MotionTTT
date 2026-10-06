"""Finite reverse-order preparation backfill on five cards.
Calls the bound existing CLI; per-bank locks prevent duplicate computation.
"""
import os,sys,json,time,subprocess,fcntl,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT)]
from motionttt.expansion.common import *
handle=(OUT/'preparation_middle_assist.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=load_plan();queue=collections.deque(reversed(range(min(91,len(p['development'])))));active={};state={'complete':False,'jobs':{},'gpus':[0,1,2,3,4],'plan_sha256':sha256_file(OUT/'plan.json'),'script_sha256':sha256_file(Path(__file__))}

def save():
 state['remaining_dispatch_indices']=len(queue);state['updated']=time.time();write(OUT/'preparation_middle_assist_status.json',state)
def ready(index):
 row=p['development'][index]
 return all((support_dir(row,key,seed,track)/'receipt.json').exists() for track in ['oracle_control','observed'] for key in (p['cells'] if track=='oracle_control' else ['same_matched_near']) for seed in SUPPORT_SEEDS)
try:
 while queue or active:
  parent=json.loads((OUT/'status.json').read_text())
  if parent.get('error'):raise RuntimeError('Parent pipeline failed; terminating only owned preparation helpers')
  for gpu,(key,proc,stream) in list(active.items()):
   if proc.poll() is not None:
    state['jobs'][key].update(exit=proc.returncode,ended=time.time());stream.close();del active[gpu]
    if proc.returncode:raise RuntimeError(key+' failed')
  for gpu in state['gpus']:
   if gpu in active:continue
   while queue:
    index=queue.popleft()
    if ready(index):continue
    key=f'middle_assist_dev_{index}';stream=(OUT/'logs'/f'{key}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
    proc=subprocess.Popen([str(ROOT/'assets/environments/pilot/bin/python'),str(ROOT/'scripts/run_expansion.py'),'prepare','--split','development','--rank',str(index),'--workers',str(len(p['development']))],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    active[gpu]=(key,proc,stream);state['jobs'][key]={'pid':proc.pid,'exit':None,'gpu':gpu,'index':index,'started':time.time()};print('dispatch',key,gpu,flush=True);break
  save();time.sleep(5)
 state['complete']=True;save()
except BaseException as exc:
 state['error']=str(exc);save()
 for key,proc,stream in active.values():
  if proc.poll() is None:proc.terminate()
 raise
