"""Persistent finite post-training stages. GPU fill has a separate lifetime."""
from __future__ import annotations
import fcntl,json,os,shlex,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path('/kling_test/gen4/wuzihao08/MotionTTT')
OUT=ROOT/'assets/runs/paper_evaluation_genmo1024_20261101_v1'
HOSTS=('a800bcctest0130-bd.bce.kwaidc.com','a800bcctest0054-bd.bce.kwaidc.com')
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,p)
def launch(script,args,log,devices=None):
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','WANDB_MODE':'online'}
    if devices is not None:env['CUDA_VISIBLE_DEVICES']=','.join(map(str,devices))
    shell='source /kling_test/gen4/wuzihao08/activate_base.sh && exec '+shlex.join(['python','-u',str(ROOT/'scripts'/script),*args])
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab',buffering=0) as f:
        return subprocess.Popen(['bash','-lc',shell],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
def checked(script,args,log,devices=None):
    p=launch(script,args,log,devices);code=p.wait()
    write(Path(log).with_suffix('.exit.json'),dict(exit_code=code,finished=time.time(),script=script,args=args))
    if code:raise RuntimeError(f'{script} {args} exited {code}; see {log}')
def main():
    host=socket.gethostname();assert host in HOSTS;node=HOSTS.index(host)
    d=OUT/'pipeline'/host;d.mkdir(parents=True,exist_ok=True)
    lock=(d/'lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(d/'status.json',dict(stage='waiting_training',complete=False,pid=os.getpid(),time=time.time()))
    while not (OUT/'training_queue_complete.json').exists():
        failures=list((OUT/'queue').glob('FAILED_*.json'))
        if failures:raise RuntimeError('Training queue failure; automatic next stages refused')
        time.sleep(30)
    if node==0:
        # Final checkpoint flags can precede another node's logger shutdown.
        # Do not let the first idle coordinator certify a still-running rank.
        while True:
            tasks=list((OUT/'queue').glob('*.task.json'))
            pending=[p for p in tasks if not p.with_suffix('.exit.json').exists()]
            exits=[dict(task=str(p),**read(p.with_suffix('.exit.json'))) for p in tasks if p.with_suffix('.exit.json').exists()]
            bad=[r for r in exits if r['exit_code']!=0]
            if bad:raise RuntimeError('A training/probe process failed after checkpoint publication')
            if tasks and not pending:
                recovery=OUT/'revisions/static_rendezvous_20261103/acknowledged_startup_failure.json'
                archived=[]
                if recovery.exists():
                    ack=read(recovery)
                    assert ack['complete'] and ack['before_model_initialization'] and ack['checkpoint_unchanged']
                    archived=[dict(path=str(recovery),sha256=__import__('hashlib').sha256(recovery.read_bytes()).hexdigest(),failure=ack)]
                write(OUT/'training_process_acceptance.json',dict(complete=True,processes=len(exits),exits=exits,
                    every_accepted_process_exit_zero=True,archived_startup_failures=archived,
                    checkpoint_marker_alone_not_used=True,time=time.time()))
                break
            time.sleep(5)
        if not (OUT/'training_acceptance.json').exists():checked('paper_eval_genmo1024.py',['verify'],d/'verify.log',[])
        if not (OUT/'evaluation_plan.json').exists():checked('paper_eval_genmo1024_evaluate.py',['prepare'],d/'prepare.log',[])
        if not (OUT/'preflight/evaluation_smoke.json').exists():
            write(OUT/'queue'/f'{host}.active.json',dict(time=time.time(),gpus=[0],stage='evaluation_smoke'))
            checked('paper_eval_genmo1024_evaluate.py',['smoke'],d/'smoke.log',[0])
    while not (OUT/'preflight/evaluation_smoke.json').exists():time.sleep(15)
    assert read(OUT/'preflight/evaluation_smoke.json')['complete']
    write(d/'status.json',dict(stage='inference_and_score',complete=False,pid=os.getpid(),time=time.time()))
    processes=[]
    write(OUT/'queue'/f'{host}.active.json',dict(time=time.time(),gpus=list(range(8)),stage='evaluation'))
    for i in range(8):
        log=d/f'inference_{i}.log';p=launch('paper_eval_genmo1024_evaluate.py',['inference','--rank',str(node*8+i)],log,[i]);processes.append((p,log))
    for i in range(4):
        log=d/f'score_{i}.log';p=launch('paper_eval_genmo1024_evaluate.py',['score','--rank',str(node*4+i),'--workers','8'],log,[]);processes.append((p,log))
    while processes:
        waiting=[]
        for p,log in processes:
            code=p.poll()
            if code is None:waiting.append((p,log));continue
            write(log.with_suffix('.exit.json'),dict(exit_code=code,finished=time.time()))
            if code:raise RuntimeError(f'Post-training worker exited {code}: {log}')
        processes=waiting;time.sleep(10)
    write(OUT/'queue'/f'{host}.active.json',dict(time=time.time(),gpus=[],stage='evaluation_complete'))
    write(d/'workers_complete.json',dict(complete=True,time=time.time()))
    if node==0:
        while not (OUT/'pipeline'/HOSTS[1]/'workers_complete.json').exists():time.sleep(15)
        checked('paper_eval_genmo1024_evaluate.py',['aggregate'],d/'aggregate.log',[])
    write(d/'status.json',dict(stage='awaiting_actual_visual_review',numeric_workers_complete=True,complete=False,
        gpu_fill_kept_running=True,time=time.time()))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(OUT/'pipeline'/socket.gethostname()/'error.json',dict(type=type(e).__name__,message=str(e),time=time.time(),fill_manager_left_running=True))
        raise
