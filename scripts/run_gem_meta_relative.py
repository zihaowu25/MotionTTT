"""Finite 8-H800 queue; no recurring scheduler and no automatic visual approval."""
import os,sys,time,subprocess,signal,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_relative as e
OUT=e.OUT

def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=open(OUT/'executor.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=e.bound()
    for x in ['logs','processes']:(OUT/x).mkdir(exist_ok=True)
    def status(stage,**kwargs):
        e.rt.write(OUT/'status.json',dict(stage=stage,pid=os.getpid(),complete=False,elapsed=time.time()-plan['started'],deadline=plan['deadline'],**kwargs))
    def jobs(stage,tasks,slots):
        queue=list(tasks);idle=list(slots);active=[]
        while queue or active:
            while queue and idle:
                name,args=queue.pop(0);gpu=idle.pop(0);dest=OUT/'processes'/(name+'.exit.json')
                if dest.exists() and e.read(dest)['exit_code']==0:idle.append(gpu);continue
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',WANDB_MODE='offline',PYTHONUNBUFFERED='1')
                log=open(OUT/'logs'/(name+'.log'),'a')
                p=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                e.rt.write(OUT/'processes'/(name+'.json'),dict(pid=p.pid,gpus=gpu,argv=args,started=time.time()))
                active.append((name,p,log,gpu))
            status(stage,queued=len(queue),active=[dict(name=n,pid=p.pid,gpus=g) for n,p,f,g in active])
            remaining=[];bad=[]
            for name,p,f,g in active:
                code=p.poll()
                if code is None:remaining.append((name,p,f,g));continue
                f.close();idle.append(g);e.rt.write(OUT/'processes'/(name+'.exit.json'),dict(exit_code=code,finished=time.time()))
                if code:bad.append((name,code))
            active=remaining
            if bad or time.time()>plan['deadline']:
                for n,p,f,g in active:os.killpg(p.pid,signal.SIGTERM)
                for n,p,f,g in active:
                    try:p.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    f.close()
                raise RuntimeError(dict(stage=stage,bad=bad,deadline=time.time()>plan['deadline']))
            if active:time.sleep(20)
        print('Completed',stage,flush=True)
    def task(stage,name,rank=None,workers=None):
        args=[sys.executable,'scripts/gem_meta_relative.py',stage]
        if name is not None:args+=['--name',name]
        if rank is not None:args+=['--rank',str(rank),'--workers',str(workers)]
        return args
    try:
        train=[(n,[str(Path(sys.executable).parent/'torchrun'),'--standalone','--nproc_per_node=2','scripts/gem_meta_relative.py','train','--name',n]) for n in e.JOBS]
        jobs('training',train,['0,1','2,3','4,5','6,7'])
        for n in e.JOBS:
            r=e.read(OUT/'training'/n/'complete.json')
            assert r['complete'] and r['updates']==64 and r['final_sha']==e.rt.sha(OUT/'training'/n/'final.pt')
        jobs('reuse',[('reuse',task('reuse',None))],['0'])
        jobs('diagnostic',[(f'diagnostic_{i}',task('diagnostic',None,i,8)) for i in range(8)],[str(i) for i in range(8)])
        jobs('calibrate',[('calibrate',task('calibrate',None))],['0'])
        jobs('verify_calibration',[(f'verify_calibration_{i}',task('verify_calibration',None,i,8)) for i in range(8)],[str(i) for i in range(8)])
        jobs('inference',[(f'infer_{n}_{i}',task('infer',n,i,16)) for n in e.JOBS for i in range(16)],[str(i) for i in range(8)]*2)
        jobs('evaluation',[(f'evaluate_{n}_{i}',task('evaluate',n,i,8)) for n in e.JOBS for i in range(8)],[str(i) for i in range(8)])
        jobs('summary',[('summary',task('summarize',None))],['0'])
        names=['relative_v1_hv11','relative_v1_relative11']
        jobs('matched',[(f'matched_{n}_{i}',task('matched',n,i,16)) for n in names for i in range(16)],[str(i) for i in range(8)]*2)
        jobs('matched_evaluation',[(f'matched_evaluate_{n}_{i}',task('matched_evaluate',n,i,8)) for n in names for i in range(8)],[str(i) for i in range(8)])
        jobs('render_plan',[('render_plan',[sys.executable,'scripts/render_gem_meta_relative.py','plan'])],['0'])
        jobs('render',[(f'render_{i}',[sys.executable,'scripts/render_gem_meta_relative.py','render','--rank',str(i),'--workers','8']) for i in range(8)],[str(i) for i in range(8)])
        status('awaiting_postflight_and_actual_image_review',numerical_complete=True,training_complete=True)
    except Exception as exc:status('error',error=repr(exc));raise

if __name__=='__main__':main()

