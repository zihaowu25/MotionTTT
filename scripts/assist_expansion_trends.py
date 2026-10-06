"""Finite early E3 input preparation after all selection inputs are sealed.
Uses unchanged per-bank locks; the canonical follow-up executor reuses receipts.
"""
import os,sys,time,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.expansion.common import *
from motionttt.expansion.stability import lock
handle=(OUT/'early_trend_preparation.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
e3=lock();state={'complete':False,'jobs':{},'plan_sha256':sha256_file(OUT/'plan.json'),'E3_plan_sha256':sha256_file(OUT/'E3/plan.json'),'selection_sha256':sha256_file(OUT/'selection.json'),'script_sha256':sha256_file(Path(__file__)),'selection_inputs_complete':True,'target_balanced_diagnostic_not_used_for_selection':True,'started':time.time()};jobs=[]
def save():state['updated']=time.time();write(OUT/'early_trend_preparation_status.json',state)
try:
 for rank in range(4):
  stream=(OUT/'logs'/f'early_trend_{rank}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1');proc=subprocess.Popen([str(ROOT/'assets/environments/pilot/bin/python'),'-c',f'from motionttt.expansion.stability import prepare_worker; prepare_worker({rank},4)'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);jobs.append((rank,proc,stream));state['jobs'][str(rank)]={'pid':proc.pid,'gpu':rank,'exit':None};save()
 while any(p.poll() is None for _,p,_ in jobs):
  for rank,p,_ in jobs:
   if p.poll() is not None:
    state['jobs'][str(rank)]['exit']=p.returncode
    if p.returncode:raise RuntimeError('Early trend worker failed')
  save();time.sleep(5)
 for rank,p,stream in jobs:
  state['jobs'][str(rank)]['exit']=p.returncode;stream.close()
  if p.returncode:raise RuntimeError('Early trend worker failed')
 state['complete']=True;save()
except BaseException as exc:
 state['error']={'type':type(exc).__name__,'message':str(exc)};save()
 for _,p,_ in jobs:
  if p.poll() is None:p.terminate()
 raise
