"""Finite four-GPU offline diagnostic executor; no scheduler or online labels."""
import os,sys,time,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.expansion.common import *
handle=(OUT/'strict_budget_diagnostics_v2.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);state={'complete':False,'jobs':{},'script_sha256':sha256_file(Path(__file__))};jobs=[]
def save():state['updated']=time.time();write(OUT/'strict_budget_diagnostics_v2/status.json',state)
try:
 for rank,gpu in enumerate([1,3,5,7]):
  stream=(OUT/'logs'/f'strict_v2_direction_{rank}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1');p=subprocess.Popen([str(ROOT/'assets/environments/pilot/bin/python'),'-c',f'from motionttt.expansion.strict_directions_v2 import worker; worker({rank},4)'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);jobs.append((rank,p,stream));state['jobs'][str(rank)]={'gpu':gpu,'pid':p.pid,'exit':None};save()
 while any(p.poll() is None for _,p,_ in jobs):
  for rank,p,_ in jobs:
   if p.poll() is not None:
    state['jobs'][str(rank)]['exit']=p.returncode
    if p.returncode:raise RuntimeError('Strict diagnostic worker failed')
  save();time.sleep(5)
 for rank,p,stream in jobs:
  state['jobs'][str(rank)]['exit']=p.returncode;stream.close()
  if p.returncode:raise RuntimeError('Strict diagnostic worker failed')
 from motionttt.expansion.strict_directions_v2 import summarize
 summarize();state['complete']=True;save()
except BaseException as exc:
 state['error']={'type':type(exc).__name__,'message':str(exc)};save()
 for _,p,_ in jobs:
  if p.poll() is None:p.terminate()
 raise
