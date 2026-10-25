"""Finite formal-training supervisor. No scheduler or repeated task registration."""
import os,sys,time,json,subprocess,fcntl,signal,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/runs/gem_meta_formal_v1'
PY=sys.executable;CORE=ROOT/'scripts/gem_meta_formal.py'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial');q.write_text(json.dumps(x,indent=2));os.replace(q,p)
def launch(name,args,gpus=None,world=1):
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    if gpus is not None:env['CUDA_VISIBLE_DEVICES']=gpus
    log=OUT/'executor'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
    cmd=[PY]
    if world==2:cmd+=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
    cmd += [str(CORE)]+args
    handle=log.open('a');p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True);handle.close()
    write(OUT/'executor'/f'{name}.json',dict(pid=p.pid,command=cmd,gpus=gpus,world_size=world,started=time.time(),complete=False))
    return name,p
def finish(job):
    name,p=job;rc=p.poll()
    if rc is None:return False
    path=OUT/'executor'/f'{name}.json';r=read(path);r.update(exit_code=rc,ended=time.time(),complete=rc==0);write(path,r)
    if rc:raise RuntimeError(f'{name} failed exit {rc}; see executor log')
    return True
def run(name,args,gpus=None,world=1):
    job=launch(name,args,gpus,world)
    while not finish(job):time.sleep(10)
def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'executor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(OUT/'executor_pid.json',dict(pid=os.getpid(),host=socket.gethostname(),started=time.time()))
    jobs=[]
    def stop(*args):
        for _,p in jobs:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        if not (OUT/'plan.json').exists():run('prepare',['prepare'])
        for name,gpu,world in [('math_smoke',None,1),('reference','6',1),('distributed_smoke','6,7',2)]:
            receipt=OUT/'preflight'/({'math_smoke':'math','distributed_smoke':'distributed'}.get(name,name)+'.json')
            if not receipt.exists() or not read(receipt).get('complete'):run(name,[name],gpu,world)
        # Credentials remain in the environment. Offline logs are durable when network is unavailable.
        try:
            import urllib.request
            urllib.request.urlopen('https://api.wandb.ai/healthz',timeout=5).close()
            os.environ['WANDB_MODE']='online'
        except Exception:os.environ['WANDB_MODE']='offline'
        os.environ['WANDB_INIT_TIMEOUT']='30'
        run('docs_start',['docs'])
        for seed,gpu in [(11,'0,1'),(29,'2,3'),(47,'4,5')]:
            complete=OUT/'training'/f'seed{seed}'/'complete.json'
            if not complete.exists() or not read(complete).get('complete'):jobs.append(launch(f'train_seed{seed}',['train','--seed',str(seed)],gpu,2))
        active=None;done=set();last_gpu=0
        while jobs or active or len(done)<9:
            for job in list(jobs):
                if finish(job):jobs.remove(job)
            if active and all(p.poll() is not None for _,p in active[1]):
                for j in active[1]:finish(j)
                done.add(active[0]);active=None
            for seed in [11,29,47]:
                for step in [256,512,1024]:
                    key=(seed,step)
                    if key in done or active and key==active[0]:continue
                    snap=OUT/'training'/f'seed{seed}'/('final.complete.json' if step==1024 else f'update{step:05d}.complete.json')
                    if not snap.exists():continue
                    panel=read(OUT/'plan.json')['development_panel'];folder=OUT/'monitor'/f'seed{seed}'/f'update{step:05d}'
                    if all((folder/(i+'.json')).exists() for i in panel):done.add(key);continue
                    if active is None:
                        work=[launch(f'monitor_{seed}_{step}_{rank}',['monitor','--seed',str(seed),'--step',str(step),'--rank',str(rank)],str(6+rank)) for rank in range(2)]
                        active=(key,work)
            if time.time()-last_gpu>300:
                result=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw','--format=csv,noheader'],capture_output=True,text=True)
                with (OUT/'executor/gpu.csv').open('a') as f:f.write(str(time.time())+'\n'+result.stdout)
                last_gpu=time.time()
            if not jobs and active is None and len(done)<9:
                raise RuntimeError('Training exited without required final snapshots')
            time.sleep(20)
        for seed in [11,29,47]:
            if not (OUT/'verification'/f'seed{seed}.json').exists():run(f'verify_{seed}',['verify','--seed',str(seed)],'6')
        run('accept',['accept'])
    except BaseException as exc:
        write(OUT/'executor_error.json',dict(error=repr(exc),time=time.time()))
        for _,p in jobs:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        raise
if __name__=='__main__':main()

