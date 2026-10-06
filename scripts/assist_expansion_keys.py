"""Finite missing-key backfill; uses the unchanged per-bank preparation locks."""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.expansion.common import *
handle=(OUT/'preparation_key_assist.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=load_plan();tasks=[]
for index,row in enumerate(p['development']):
 for track in ['observed','oracle_control']:
  for key in (['same_matched_near'] if track=='observed' else list(reversed(p['cells']))):
   if any(not (support_dir(row,key,s,track)/'receipt.json').exists() for s in SUPPORT_SEEDS):tasks.append((index,track,key))
state={'complete':False,'initial_tasks':tasks,'jobs':[],'script_sha256':sha256_file(Path(__file__)),'plan_sha256':sha256_file(OUT/'plan.json')};active={};gpus=[5,7]
def save():state['updated']=time.time();write(OUT/'preparation_key_assist_status.json',state)
try:
 while tasks or active:
  for gpu,item in list(active.items()):
   proc,stream,record=item
   if proc.poll() is not None:
    record['exit']=proc.returncode;stream.close();del active[gpu]
    if proc.returncode:raise RuntimeError('key helper failed')
  for gpu in gpus:
   if gpu in active:continue
   while tasks:
    index,track,key=tasks.pop(0);row=p['development'][index]
    if all((support_dir(row,key,s,track)/'receipt.json').exists() for s in SUPPORT_SEEDS):continue
    stream=(OUT/'logs'/f'key_assist_{index}_{track}_{key}.log').open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1');code=f'from motionttt.expansion.prepare import worker; worker({index},112,split="development",keys={[key]!r},tracks={[track]!r})';proc=subprocess.Popen([str(ROOT/'assets/environments/pilot/bin/python'),'-c',code],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);r={'index':index,'track':track,'key':key,'gpu':gpu,'pid':proc.pid,'exit':None};state['jobs'].append(r);active[gpu]=(proc,stream,r);break
  save();time.sleep(5)
 state['complete']=True;save()
except BaseException as exc:
 state['error']={'type':type(exc).__name__,'message':str(exc)};save()
 for proc,_,_ in active.values():
  if proc.poll() is None:proc.terminate()
 raise
