"""Finite eight-GPU executor. No scheduler and no automatic visual approval."""
import os,sys,time,json,subprocess,fcntl,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_budget as exp
OUT=exp.OUT

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 lock=open(OUT/'executor.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 p=exp.bound();started=time.time()
 for d in ['logs','processes']:(OUT/d).mkdir(exist_ok=True)
 def status(stage,**kw):exp.rt.write(OUT/'execution_status.json',dict(stage=stage,pid=os.getpid(),elapsed=time.time()-started,deadline=p['deadline'],complete=False,**kw))
 def jobs(stage,tasks,slots):
  queue=list(tasks);running=[];idle=list(slots)
  while queue or running:
   while queue and idle:
    name,args=queue.pop(0);gpu=idle.pop(0);receipt=OUT/'processes'/(name+'.exit.json')
    if receipt.exists() and exp.read(receipt)['exit_code']==0:idle.append(gpu);continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',WANDB_MODE='offline',PYTHONUNBUFFERED='1')
    stream=open(OUT/'logs'/(name+'.log'),'a');proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    exp.rt.write(OUT/'processes'/(name+'.json'),dict(pid=proc.pid,gpus=gpu,argv=args,started=time.time()))
    running.append((name,proc,stream,gpu))
   status(stage,queued=len(queue),running=[dict(name=n,pid=x.pid,gpus=g) for n,x,f,g in running])
   keep=[];failed=[]
   for name,proc,stream,gpu in running:
    code=proc.poll()
    if code is None:keep.append((name,proc,stream,gpu));continue
    stream.close();idle.append(gpu);exp.rt.write(OUT/'processes'/(name+'.exit.json'),dict(exit_code=code,finished=time.time()))
    if code:failed.append((name,code))
   running=keep
   if failed or time.time()>p['deadline']:
    for n,proc,f,g in running:
     os.killpg(proc.pid,signal.SIGTERM)
    for n,proc,f,g in running:
     try:proc.wait(timeout=20)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     f.close()
    raise RuntimeError(dict(stage=stage,failed=failed,deadline_reached=time.time()>p['deadline']))
   if running:time.sleep(20)
  print('Completed',stage,flush=True)
 try:
  train=[(n,[str(Path(sys.executable).parent/'torchrun'),'--standalone','--nproc_per_node=2','scripts/gem_meta_budget.py','train','--name',n]) for n in exp.JOBS]
  jobs('training',train,['0,1','2,3','4,5','6,7'])
  for n in exp.JOBS:
   r=exp.read(OUT/'training'/n/'complete.json');assert r['complete'] and r['updates']==exp.JOBS[n]['target']
   assert r['final_sha']==exp.rt.sha(OUT/'training'/n/'final.pt')
  jobs('reuse',[('reuse',[sys.executable,'scripts/gem_meta_budget.py','reuse'])],['0'])
  names=['HV_s11_n64',*exp.JOBS]
  jobs('inference',[(f'infer_{n}_{i}',[sys.executable,'scripts/gem_meta_budget.py','infer','--name',n,'--rank',str(i),'--workers','16']) for n in names for i in range(16)],[str(i) for i in range(8)]*2)
  jobs('evaluation',[(f'evaluate_{n}_{i}',[sys.executable,'scripts/gem_meta_budget.py','evaluate','--name',n,'--rank',str(i),'--workers','8']) for n in names for i in range(8)],[str(i) for i in range(8)])
  jobs('summary',[('summary',[sys.executable,'scripts/gem_meta_budget.py','summarize'])],['0'])
  jobs('visual_selection',[('visual_selection',[sys.executable,'scripts/render_gem_meta_budget.py','plan'])],['0'])
  jobs('render',[(f'render_{i}',[sys.executable,'scripts/render_gem_meta_budget.py','render','--rank',str(i),'--workers','8']) for i in range(8)],[str(i) for i in range(8)])
  status('awaiting_actual_visual_review',numerical_finished=True,media_exported=True,training_complete=True)
 except Exception as e:
  status('error',error=repr(e));raise
if __name__=='__main__':main()
