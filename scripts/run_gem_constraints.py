"""Finite process executor; no scheduled task and no automatic visual approval."""
import os,sys,time,json,subprocess,fcntl,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'assets/runs/gem_training_constraints_v3';OUT.mkdir(parents=True,exist_ok=True)
lock=open(OUT/'executor.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
VARIANTS=['coverage_original','coverage_visible','coverage_balanced','coverage_both']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):
 q=p.with_suffix('.partial');q.write_text(json.dumps(x,indent=2)+'\n');os.replace(q,p)
def status(stage,**kw):write(OUT/'execution_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),complete=False,**kw))
def run_jobs(stage,jobs):
 tasks=[]
 for name,gpus,args in jobs:
  done=OUT/'processes'/(name+'.exit.json')
  if done.exists():
   assert read(done)['exit_code']==0,('failed previous task',name)
   continue
  f=open(OUT/'logs'/(name+'.log'),'a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,OMP_NUM_THREADS='4',WANDB_INIT_TIMEOUT='120')
  p=subprocess.Popen(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  write(OUT/'processes'/(name+'.json'),dict(pid=p.pid,gpus=gpus,argv=args,started=time.time()));tasks.append((name,p,f))
 while tasks:
  status(stage,running=[dict(name=n,pid=p.pid) for n,p,f in tasks])
  remaining=[];bad=[]
  for name,p,f in tasks:
   code=p.poll()
   if code is None:remaining.append((name,p,f));continue
   f.close();write(OUT/'processes'/(name+'.exit.json'),dict(exit_code=code,finished=time.time()))
   if code:bad.append((name,code))
  if bad:
   # Retain healthy jobs; stop scheduling further stages and surface failure.
   status('error',failures=bad,still_running=[dict(name=n,pid=p.pid) for n,p,f in remaining]);raise RuntimeError(bad)
  tasks=remaining
  if tasks:time.sleep(30)
for d in ['logs','processes']: (OUT/d).mkdir(exist_ok=True)
try:
 gate=read(OUT/'engineering_review.json');assert gate['passed']
 plan=read(OUT/'plan.json');assert gate['plan_sha']==sha(OUT/'plan.json') and plan['script_sha']==sha(ROOT/'scripts/gem_training_constraints.py')
 executables=['gem_training_constraints.py','gem_constraints_evaluate.py','run_gem_constraints.py'];binding={p:sha(ROOT/'scripts'/p) for p in executables}
 bp=OUT/'executor_binding.json'
 if bp.exists():assert read(bp)==binding
 else:write(bp,binding)
 run_jobs('training',[(v,f'{2*i},{2*i+1}',[str(Path(sys.executable).parent/'torchrun'),'--standalone','--nproc_per_node=2','scripts/gem_training_constraints.py','train','--variant',v]) for i,v in enumerate(VARIANTS)])
 for v in VARIANTS:
  c=read(OUT/'training'/v/'complete.json');assert c['cursor']==len(plan['schedule']) and not c['debug'];assert c['final_sha']==sha(OUT/'training'/v/'final.pt')
 # Sequential models, parallel disjoint evaluation shards. Preserve fixed final-step outputs.
 for variant,checkpoint in [(v,'final') for v in VARIANTS]+[('coverage_original','update01024')]:
  for action in ['infer','evaluate']:
   name=f'{action}_{variant}_{checkpoint}'
   run_jobs(name,[(f'{name}_{i}',str(i),[sys.executable,'scripts/gem_constraints_evaluate.py',action,'--variant',variant,'--checkpoint',checkpoint,'--rank',str(i),'--workers','8']) for i in range(8)])
 run_jobs('summarize',[('summarize','0',[sys.executable,'scripts/gem_constraints_evaluate.py','summarize'])])
 status('awaiting_visual_export_and_actual_review',numerical_finished=True,source_binding=binding)
except Exception as exc:
 status('executor_error',error=str(exc));raise
