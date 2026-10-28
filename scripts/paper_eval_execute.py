"""Finite per-GPU paper queue supervisor with explicit child exit receipts."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_panel import read,write,sha
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1'
def main():
    p=argparse.ArgumentParser();p.add_argument('--backbone',choices=['genmo','duomo'],required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--stages',nargs='+',default=['main','ablations','sampling']);args=p.parse_args()
    assert 0<=args.gpu<8
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuid={int(line.split(',')[0]):line.split(',')[1].strip() for line in devices.splitlines()}[args.gpu]
    dest=OUT/'execution'/f'{args.backbone}_gpu{args.gpu}';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        binding=dict(plan_sha256=sha(OUT/'plan.json'),protocol_sha256=sha(OUT/'protocol.json'),worker_sha256=sha(ROOT/'scripts/paper_eval_worker.py'),supervisor_sha256=sha(__file__),backbone=args.backbone,gpu_uuid=uuid,stages=args.stages)
        if (dest/'binding.json').exists():assert read(dest/'binding.json')==binding
        else:write(dest/'binding.json',binding)
        for stage in args.stages:
            rp=dest/(stage+'.exit.json')
            if rp.exists():assert read(rp)['exit_code']==0;continue
            assert sha(ROOT/'scripts/paper_eval_worker.py')==binding['worker_sha256'],'Worker source changed; inspect and migrate explicitly'
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            command=[sys.executable,str(ROOT/'scripts/paper_eval_worker.py'),'--backbone',args.backbone,'--stage',stage,'--rank',str(args.gpu),'--queue']
            with (dest/(stage+'.log')).open('a') as log:
                start=time.time();child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(dest/'status.json',dict(stage=stage,pid=child.pid,supervisor_pid=os.getpid(),gpu_uuid=uuid,complete=False,binding=binding,started=start))
                result=child.wait()
            write(rp,dict(stage=stage,exit_code=result,command=command,started=start,ended=time.time(),binding=binding))
            if result:raise SystemExit(result)
        write(dest/'status.json',dict(complete=True,supervisor_pid=os.getpid(),binding=binding,ended=time.time()))
if __name__=='__main__':main()
