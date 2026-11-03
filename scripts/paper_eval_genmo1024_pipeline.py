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
def identity(pid):
    try:
        p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ticks=s[19],state=s[0],args=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x])
    except (OSError,IndexError):return None
def checksum(path):
    return __import__('hashlib').sha256(Path(path).read_bytes()).hexdigest()
class RecordedProcess:
    """Adopt a surviving wrapper or reuse an actual, recorded zero exit."""
    def __init__(self,spec):self.spec=Path(spec)
    def poll(self):
        e=self.spec.with_suffix('.exit.json')
        if e.exists():return read(e)['exit_code']
        p=self.spec.with_suffix('.started.json')
        if not p.exists():raise RuntimeError('Unproven prior worker start: '+str(self.spec))
        old=read(p)['wrapper'];now=identity(old['pid'])
        if now and now['ticks']==old['ticks'] and now['state']!='Z':return None
        raise RuntimeError('Worker vanished without an actual exit receipt: '+str(self.spec))
    def wait(self):
        while True:
            value=self.poll()
            if value is not None:return value
            time.sleep(5)
def run_child(spec):
    spec=Path(spec);job=read(spec)
    assert checksum(ROOT/'scripts'/job['script'])==job['source_sha256']
    assert checksum(OUT/'evaluation_plan.json')==job['evaluation_plan_sha256']
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','WANDB_MODE':'online'}
    if job['devices'] is not None:env['CUDA_VISIBLE_DEVICES']=','.join(map(str,job['devices']))
    shell='source /kling_test/gen4/wuzihao08/activate_base.sh && exec '+shlex.join(['python','-u',str(ROOT/'scripts'/job['script']),*job['args']])
    with Path(job['log']).open('ab',buffering=0) as f:
        child=subprocess.Popen(['bash','-lc',shell],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        start=dict(wrapper=identity(os.getpid()),child=identity(child.pid),started=time.time(),spec_sha256=checksum(spec))
        write(spec.with_suffix('.started.json'),start)
        code=child.wait()
    write(spec.with_suffix('.exit.json'),dict(**start,exit_code=code,finished=time.time(),actual_child_wait=True))
    return code
def launch(script,args,log,devices=None):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    spec=log.with_suffix('.task.json')
    job=dict(script=script,args=args,log=str(log),devices=devices,source_sha256=checksum(ROOT/'scripts'/script),evaluation_plan_sha256=checksum(OUT/'evaluation_plan.json'))
    if spec.exists():
        assert read(spec)==job,'Post-worker resume binding changed'
        return RecordedProcess(spec)
    write(spec,job)
    with log.with_suffix('.launcher.log').open('ab',buffering=0) as f:
        return subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'run-child','--spec',str(spec)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
def exit_receipt(log,code):
    path=Path(log).with_suffix('.task.exit.json')
    record=read(path)
    assert record['exit_code']==code and record['actual_child_wait']
    return record
def checked(script,args,log,devices=None):
    p=launch(script,args,log,devices);code=p.wait();exit_receipt(log,code)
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
            exit_receipt(log,code)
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
    if len(sys.argv)>1:
        assert sys.argv[1]=='run-child' and sys.argv[2]=='--spec' and len(sys.argv)==4
        sys.exit(run_child(sys.argv[3]))
    try:main()
    except BaseException as e:
        write(OUT/'pipeline'/socket.gethostname()/'error.json',dict(type=type(e).__name__,message=str(e),time=time.time(),fill_manager_left_running=True))
        raise
