"""Finite rendering queue for the eight explicitly authorized demo cases."""
import concurrent.futures,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'assets/runs/qualitative_formal_v1'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);q=p.with_suffix('.partial');q.write_text(json.dumps(v,indent=2));q.replace(p)
def run(task):
 b,c,folder,case=task;log=folder/'render.log';start=time.time()
 vm=folder/'video_manifest.json'
 if vm.exists():
  v=read(vm)
  assert v['complete'] and all(hashlib.sha256((folder/f).read_bytes()).hexdigest()==h for f,h in v['files'].items())
  print('RESUMED_VERIFIED_MEDIA',b,c,flush=True);return b,c,0
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
 with log.open('a') as h:
  r=subprocess.run([sys.executable,str(ROOT/'scripts/render_motion_demo.py'),'--case-json',str(case),'--folder',str(folder),'--backbone',b],cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,timeout=7200)
 write(folder/'render_exit.json',dict(exit_code=r.returncode,complete=r.returncode==0,started=start,ended=time.time()))
 return b,c,r.returncode
lock=(RUN/'render_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=read(RUN/'plan.json');tasks=[]
for b in p['backbones']:
 for c in p['cases']:
  folder=Path(p['server_output'])/b/p['run']/c['name'];tasks.append((b,c['name'],folder,RUN/'cases'/(c['name']+'.json')))
started=time.time();deadline=started+6*3600;pending=list(tasks);active={};done={}
write(RUN/'render_queue_status.json',dict(pid=os.getpid(),complete=False,started=started,rendered=0))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 while pending or active:
  if time.time()>deadline:raise RuntimeError('Finite demo rendering deadline exceeded')
  for t in list(pending):
   b,c,folder,case=t;rp=folder/'receipt.json'
   if rp.exists() and read(rp).get('complete') and (folder/'metrics.json').exists():
    active[pool.submit(run,t)]=(b,c);pending.remove(t)
  for f,key in list(active.items()):
   if f.done():
    b,c,rc=f.result();done[b+'/'+c]=dict(exit_code=rc,complete=rc==0);del active[f]
    print('RENDER_FINISHED',b,c,rc,flush=True)
  write(RUN/'render_queue_status.json',dict(pid=os.getpid(),complete=not pending and not active and all(x['complete'] for x in done.values()),started=started,updated=time.time(),pending=[x[0]+'/'+x[1] for x in pending],active=list(active.values()),done=done))
  if pending or active:time.sleep(30)
write(RUN/'render_queue_complete.json',dict(complete=all(x['complete'] for x in done.values()),jobs=done,started=started,ended=time.time()))
if not all(x['complete'] for x in done.values()):raise SystemExit(1)
