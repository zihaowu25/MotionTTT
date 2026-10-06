"""Finite observed-v2 preparation; independent lock, no automatic image approval."""
import sys,subprocess,time,os,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT)]
from motionttt.expansion.common import *
lock=(OUT/'observed_v2.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=load_plan();state={'phase':'observed_v2','complete':False,'stage':'preparing','jobs':{}};jobs=[]
try:
 for rank in range(4):
  stream=(OUT/'logs'/f'observed_v2_prepare_{rank}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
  cmd=[str(ROOT/'assets/environments/pilot/bin/python'),'-c',f"from motionttt.expansion.observed_prepare import worker; worker({rank},4,split='development')"]
  proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);jobs.append((rank,proc,stream));state['jobs'][str(rank)]={'pid':proc.pid,'exit':None}
 write(OUT/'observed_v2_status.json',state)
 while any(proc.poll() is None for _,proc,_ in jobs):
  for rank,proc,stream in jobs:
   if proc.poll() is not None:
    state['jobs'][str(rank)]['exit']=proc.returncode
    if proc.returncode:raise RuntimeError('observed-v2 preparation failed rank '+str(rank))
  write(OUT/'observed_v2_status.json',state);time.sleep(5)
 for rank,proc,stream in jobs:
  state['jobs'][str(rank)]['exit']=proc.returncode
  if proc.returncode:raise RuntimeError('observed-v2 failed rank '+str(rank))
  stream.close()
 from motionttt.expansion.review import export
 export(tracks=['observed_v2'],subdirectory='observed_v2_audit')
 state.update(complete=True,stage='awaiting_actual_input_visual_review');write(OUT/'observed_v2_status.json',state)
except BaseException as exc:
 state.update(stage='failed',error=str(exc));write(OUT/'observed_v2_status.json',state)
 for _,proc,_ in jobs:
  if proc.poll() is None:proc.terminate()
 raise
