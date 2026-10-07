"""Finite additional preparation lanes; per-condition locks prevent duplicate computation."""
import argparse,json,os,subprocess,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
os.environ['MOTIONTTT_POSE_RUN']=args.run_id
from motionttt.pose_recovery.runtime import OUT,gate,write
plan=gate();processes=[];logs=OUT/'logs'
source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for gpu in range(8):
 name=f'prepare_boost_{gpu+8}';log=(logs/(name+'.log')).open('a')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 cmd=[str(ROOT/'assets/environments/pilot/bin/python'),'-u','scripts/occluded_pose_ttt.py','prepare','--run-id',args.run_id,'--rank',str(gpu+8),'--workers','16']
 child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 processes.append((name,child,log,gpu));write(logs/(name+'.process.json'),dict(pid=child.pid,gpu=gpu,args=cmd,exit_code=None))
write(OUT/'preparation_boost.json',dict(complete=False,pid=os.getpid(),source_sha256=source_sha,extra_workers=8,shared_case_locks=True))
exits={}
while processes:
 finished=[]
 for name,child,log,gpu in processes:
  code=child.poll()
  if code is None:continue
  log.close();exits[name]=code;f=logs/(name+'.process.json');r=json.loads(f.read_text());r.update(exit_code=code,finished_unix=time.time());write(f,r);finished.append((name,child,log,gpu))
 processes=[r for r in processes if r not in finished]
 if processes:time.sleep(10)
write(OUT/'preparation_boost.json',dict(complete=all(code==0 for code in exits.values()),source_sha256=source_sha,exits=exits,extra_workers=8,shared_case_locks=True))
sys.exit(0 if all(code==0 for code in exits.values()) else 1)
