"""Finite bounded diagnostic executor, no scheduler and no automatic image approval."""
import os,sys,time,json,subprocess,fcntl,hashlib,signal,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'assets/runs/gem_constraints_short_v4';OUT.mkdir(parents=True,exist_ok=True)
lock=open(OUT/'executor.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
V=['coverage_original','coverage_visible','coverage_balanced','coverage_both']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial');q.write_text(json.dumps(x,indent=2)+'\n');os.replace(q,p)
start=time.time();deadline=start+4*3600
write(OUT/'budget.json',dict(started=start,deadline=deadline,training_deadline=start+9900,target_steps=64,fallback_common_checkpoint=32))
def status(stage,**kw):write(OUT/'execution_status.json',dict(stage=stage,pid=os.getpid(),elapsed=time.time()-start,complete=False,**kw))
def jobs(stage,items,cap=None):
 tasks=[]
 for name,gpus,args in items:
  f=open(OUT/'logs'/(name+'.log'),'a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,OMP_NUM_THREADS='4',WANDB_MODE='offline')
  p=subprocess.Popen(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  write(OUT/'processes'/(name+'.json'),dict(pid=p.pid,gpus=gpus,argv=args));tasks.append((name,p,f))
 while tasks:
  status(stage,running=[dict(name=n,pid=p.pid) for n,p,f in tasks]);remaining=[]
  for n,p,f in tasks:
   code=p.poll()
   if code is None:remaining.append((n,p,f));continue
   f.close();write(OUT/'processes'/(n+'.exit.json'),dict(exit_code=code))
   if code:raise RuntimeError((n,code))
  tasks=remaining
  if time.time()>min(cap or deadline,deadline) and tasks:
   for n,p,f in tasks:os.killpg(p.pid,signal.SIGTERM)
   for n,p,f in tasks:p.wait();f.close()
   if stage=='training':return False
   raise TimeoutError(stage)
  if tasks:time.sleep(20)
 return True
for d in ['logs','processes']:(OUT/d).mkdir(exist_ok=True)
try:
 plan=read(OUT/'plan.json');assert plan['script_sha']==sha(ROOT/'scripts/gem_constraints_short.py')
 assert len(plan['schedule'])==64 and len(set(plan['schedule']))==64
 write(OUT/'source_binding.json',{p.name:sha(p) for p in [ROOT/'scripts'/n for n in ['gem_constraints_short.py','gem_short_evaluate.py','run_gem_short.py','render_gem_short.py']]})
 done=jobs('training',[(v,f'{2*i},{2*i+1}',[str(Path(sys.executable).parent/'torchrun'),'--standalone','--nproc_per_node=2','scripts/gem_constraints_short.py','train','--variant',v]) for i,v in enumerate(V)],start+9900)
 selected='final' if done else 'update00032'
 for v in V:
  folder=OUT/'training'/v;p=folder/(selected+'.pt');receipt=read(p.with_suffix('.complete.json'));assert sha(p)==receipt['sha256']
  if not done:
   shutil.copy2(p,folder/'final.pt');shutil.copy2(p.with_suffix('.complete.json'),folder/'final.complete.json')
 write(OUT/'selection_receipt.json',dict(selected_checkpoint=selected,reason='fixed64' if done else 'predeclared_time_cutoff_common32',not_validation_selected=True))
 for v in V:
  for action in ['infer','evaluate']:
   jobs(action+'_'+v,[(f'{action}_{v}_{i}',str(i),[sys.executable,'scripts/gem_short_evaluate.py',action,'--variant',v,'--rank',str(i),'--workers','8']) for i in range(8)])
 jobs('summarize',[('summarize','0',[sys.executable,'scripts/gem_short_evaluate.py','summarize'])])
 jobs('render',[(f'render_{i}',str(i),[sys.executable,'scripts/render_gem_short.py','--rank',str(i),'--workers','8']) for i in range(8)])
 status('awaiting_actual_visual_review',numerical_finished=True,media_exported=True)
except Exception as e:
 status('error',error=repr(e));raise
