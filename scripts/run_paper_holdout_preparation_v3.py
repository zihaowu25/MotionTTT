"""Finite new-source preparation; no automatic image approval."""
from pathlib import Path
import subprocess,json,os,time,sys,traceback
ROOT=Path(__file__).resolve().parents[1];ASSET=ROOT/'assets/preparation/paper_sealed_v3';PYTHON=str(ROOT/'assets/environments/pilot/bin/python')
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import write

def main():
 exits={};ASSET.mkdir(parents=True,exist_ok=True);(ASSET/'logs').mkdir(exist_ok=True)
 for stage in ['screen','associate','select','materialize','extract','verify']:
  jobs=[]
  for rank in ([0] if stage in ['select','verify'] else [0,1]):
   name=f'{stage}_{rank}';log=(ASSET/'logs'/(name+'_verified.log')).open('w');args=[PYTHON,'-u','scripts/prepare_paper_holdout_v3.py',stage,'--rank',str(rank),'--workers','2'];child=subprocess.Popen(args,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2'),stdout=log,stderr=subprocess.STDOUT);jobs.append((name,child,log))
  write(ASSET/'status.json',{'stage':stage,'complete':False,'jobs':{n:p.pid for n,p,l in jobs},'exits':exits})
  for name,child,log in jobs:
   code=child.wait();log.close();exits[name]=code
   if code:write(ASSET/'status.json',{'stage':'failed','failed_job':name,'exit_code':code,'exits':exits});raise RuntimeError(f'{name} exited {code}')
 write(ASSET/'status.json',{'stage':'correspondence_ready_actual_image_review_pending','complete':False,'exit_codes':exits,'reconstruction_predictions_generated':False})
if __name__=='__main__':main()
