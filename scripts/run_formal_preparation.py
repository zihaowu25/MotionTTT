"""Auditable dataset-only orchestration; never launches model training.

Polls already authorized downloads, audits completed batches while downloading,
then processes RGB-selected samples on the GPUs that were explicitly requested.
"""
from pathlib import Path
import argparse,concurrent.futures,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from prepare_formal_sources import process
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM');OUT=ROOT/'assets/preparation/formal_v1';PYTHON=str(ROOT/'assets/environments/pilot/bin/python')
def save(x):
 p=OUT/'pipeline_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def run(stage,commands):
 marker=OUT/('stage_'+stage+'.json')
 if marker.exists() and json.loads(marker.read_text()).get('success'):return
 state={'stage':stage,'started_at':time.time(),'running':True,'success':False,'training_started':False};save(state);processes=[];logs=[]
 for rank,(cmd,env) in enumerate(commands):
  log=(OUT/(stage+f'_{rank}.log')).open('a');logs.append(log);p=subprocess.Popen([PYTHON]+cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);processes.append(p)
 state['pids']=[p.pid for p in processes];save(state)
 try:
  while any(p.poll() is None for p in processes):time.sleep(5)
  state.update(running=False,exit_codes=[p.returncode for p in processes],finished_at=time.time());state['success']=all(p.returncode==0 for p in processes);save(state);marker.write_text(json.dumps(state,indent=2)+'\n')
  if not state['success']:raise RuntimeError('Dataset stage failed: '+stage)
 finally:
  for log in logs:log.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--scenes-per-batch',type=int,default=64);p.add_argument('--gpus',default='0,1,2,3,4,5,6,7');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 # Exclude duplicate orchestrators with an advisory process lock.
 import fcntl
 lock=(OUT/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 env=dict(os.environ);report=DATA/'manifests/formal_v1/acquisition_report.json';done=set()
 while not report.exists():
  save({'stage':'download_and_camera_audit','running':True,'audited_batches':len(done),'training_started':False})
  metadata=DATA/'raw/formal_v1/scene_metadata';videos=DATA/'raw/formal_v1/videos'
  ready=[p.name for p in metadata.glob('*') if (p/'extraction.json').exists() and (videos/p.name/'extraction.json').exists() and p.name not in done]
  if ready:
   with concurrent.futures.ProcessPoolExecutor(max_workers=min(8,len(ready))) as pool:
    for result in pool.map(process,ready):done.add(result['batch'])
  time.sleep(10)
 run('cameras',[(['scripts/prepare_formal_sources.py','--stage','cameras','--workers','8'],env)])
 run('motions',[(['scripts/prepare_formal_sources.py','--stage','motions'],env)])
 run('index',[(['scripts/prepare_formal_dataset.py','--stage','index','--scenes-per-batch',str(a.scenes_per_batch)],env)])
 gpus=a.gpus.split(',');n=len(gpus)
 for stage in ['screen','associate','select','materialize','extract','verify']:
  if stage in ['select','verify']:
   run(stage,[(['scripts/prepare_formal_dataset.py','--stage',stage],env)]);continue
  # Wait for the reserved cards to be available; do not displace other work.
  while True:
   status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
   mem={r.split(',')[0].strip():int(r.split(',')[1]) for r in status.splitlines()}
   if all(mem[g]<512 for g in gpus):break
   save({'stage':'waiting_for_free_gpus','next_stage':stage,'running':True,'training_started':False});time.sleep(30)
  jobs=[]
  for rank,gpu in enumerate(gpus):
   worker=dict(env,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
   jobs.append((['scripts/prepare_formal_dataset.py','--stage',stage,'--rank',str(rank),'--workers',str(n)],worker))
  run(stage,jobs)
 save({'stage':'prepared_pending_visual_acceptance','running':False,'pipeline_complete':True,'training_ready':False,'training_started':False,'readiness_report':str(DATA/'prepared/motionttt_formal_v1/manifests/readiness.json')})
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save({'stage':'failed','running':False,'error_type':type(exc).__name__,'reason':str(exc),'training_started':False});raise
