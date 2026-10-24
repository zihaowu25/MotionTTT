"""Finite auxiliary inference, sharing the main four-hour deadline."""
import os,sys,time,subprocess,signal,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_budget_cap as cap

def main():
 folder=cap.OUT;folder.mkdir(parents=True,exist_ok=True);lock=open(folder/'executor.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 deadline=cap.exp.bound()['deadline']
 for d in ['logs','processes']:(folder/d).mkdir(exist_ok=True)
 def jobs(action,workers,slots):
  queue=[(n,i) for n in cap.METHODS for i in range(workers)];running=[];idle=list(slots)
  while queue or running:
   while queue and idle:
    name,rank=queue.pop(0);gpu=idle.pop(0);key=f'{action}_{name}_{rank}';q=folder/'processes'/(key+'.exit.json')
    if q.exists() and cap.exp.read(q)['exit_code']==0:idle.append(gpu);continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    stream=open(folder/'logs'/(key+'.log'),'a');args=[sys.executable,'scripts/gem_meta_budget_cap.py',action,'--name',name,'--rank',str(rank),'--workers',str(workers)]
    p=subprocess.Popen(args,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    cap.rt.write(folder/'processes'/(key+'.json'),dict(pid=p.pid,gpu=gpu,argv=args));running.append((key,p,stream,gpu))
   cap.rt.write(folder/'status.json',dict(stage=action,pid=os.getpid(),queued=len(queue),running=[n for n,p,f,g in running],complete=False))
   kept=[];bad=[]
   for key,p,f,g in running:
    code=p.poll()
    if code is None:kept.append((key,p,f,g));continue
    f.close();idle.append(g);cap.rt.write(folder/'processes'/(key+'.exit.json'),dict(exit_code=code))
    if code:bad.append((key,code))
   running=kept
   if bad or time.time()>deadline:
    for n,p,f,g in running:os.killpg(p.pid,signal.SIGTERM)
    raise RuntimeError((action,bad,'deadline',time.time()>deadline))
   if running:time.sleep(15)
 start=time.time();jobs('infer',16,[str(i) for i in range(8)]*2);jobs('evaluate',8,[str(i) for i in range(8)])
 cap.summarize();cap.rt.write(folder/'status.json',dict(complete=True,stage='complete',elapsed_seconds=time.time()-start,pid=os.getpid(),plan_sha=cap.rt.sha(folder/'plan.json')))
if __name__=='__main__':main()
