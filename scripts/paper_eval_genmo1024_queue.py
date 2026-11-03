"""Finite, restartable two-node queue for the matched GENMO 1024 controls."""
from __future__ import annotations
import argparse, fcntl, json, os, shlex, socket, subprocess, sys, time
from pathlib import Path

ROOT=Path('/kling_test/gen4/wuzihao08/MotionTTT')
OUT=ROOT/'assets/runs/paper_evaluation_genmo1024_20261101_v1'
QUEUE=OUT/'queue';DRIVER=ROOT/'scripts/paper_eval_genmo1024.py'
SEEDS=(11,29,47);VARIANTS=('M00','M10','M01','Static')
HOSTS=('a800bcctest0130-bd.bce.kwaidc.com','a800bcctest0054-bd.bce.kwaidc.com')

def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,p)
def process(pid):
    try:
        p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ticks=s[19],state=s[0],args=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v])
    except (OSError,IndexError):return None
def folder(v,s):return OUT/'training'/f'{v}_seed{s}'

def run_task(spec):
    job=read(spec);env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(map(str,job['gpus'])),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','WANDB_MODE':'online'}
    command=['python','-u']
    if job['variant']!='Static':
        # Disjoint GPU allocations also own disjoint fixed, non-ephemeral ports.
        # Static rendezvous shares the agent store with ranks, avoiding the
        # second ephemeral-listener race seen in standalone rendezvous.
        port=28140+min(job['gpus'])
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            check.bind(('127.0.0.1',port))
        command+=['-m','torch.distributed.run','--nnodes=1','--nproc_per_node=2',
                  '--rdzv_backend=static','--master_addr=127.0.0.1',f'--master_port={port}']
    command+=[str(DRIVER),job['action'],'--variant',job['variant'],'--seed',str(job['seed'])]
    if job['action']=='train':command+=['--until-update',str(job['until'])]
    shell='source /kling_test/gen4/wuzihao08/activate_base.sh && exec '+shlex.join(command)
    begin=time.time();status=dict(spec=job,started=begin,process=process(os.getpid()),host=socket.gethostname(),command=command,network_only_revision='static_rendezvous_20261103')
    write(Path(spec).with_suffix('.started.json'),status)
    try:
        result=subprocess.run(['bash','-lc',shell],cwd=ROOT,env=env)
        code=result.returncode;error=None
    except BaseException as e:code=127;error=repr(e)
    write(Path(spec).with_suffix('.exit.json'),dict(**status,finished=time.time(),exit_code=code,error=error))
    return code

def queue():
    host=socket.gethostname();assert host in HOSTS
    QUEUE.mkdir(parents=True,exist_ok=True)
    node_lock=(QUEUE/f'{host}.lock').open('a+');fcntl.flock(node_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=(QUEUE/'dispatch.lock').open('a+')
    active={};children={};started=time.time();errors=[]
    # A task remains owned across coordinator restarts. Never reclaim another
    # host merely because a heartbeat is late.
    for path in QUEUE.glob('*.task.json'):
        d=read(path)
        if d['host']!=host or path.with_suffix('.exit.json').exists():continue
        p=path.with_suffix('.started.json')
        if not p.exists():raise RuntimeError(f'Unresolved prior launcher: {path}')
        observed=process(read(p)['process']['pid'])
        if observed and observed['ticks']==read(p)['process']['ticks'] and observed['state']!='Z':active[str(path)]=d
        else:raise RuntimeError(f'Prior task has no proven exit: {path}')
    while True:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            for name,job in list(active.items()):
                path=Path(name);exit_path=path.with_suffix('.exit.json')
                if not exit_path.exists():continue
                result=read(exit_path)
                if name in children:children.pop(name).wait(timeout=10)
                ok=result['exit_code']==0
                proof=folder(job['variant'],job['seed'])/('migration_probe.json' if job['action']=='probe' else 'status.json')
                if ok:
                    p=read(proof);ok=p['complete'] if job['action']=='probe' else p.get('session_complete',False) and p['updates']>=job['until']
                if not ok:
                    err=dict(job=job,exit_code=result['exit_code'],proof=str(proof),time=time.time());errors.append(err)
                    write(QUEUE/f'FAILED_{job["variant"]}_{job["seed"]}.json',err)
                del active[name]
            failed=list(QUEUE.glob('FAILED_*.json'))
            all_jobs=[(v,s) for v in VARIANTS for s in SEEDS]
            probing=any(not (folder(v,s)/'migration_probe.json').exists() or not read(folder(v,s)/'migration_probe.json').get('complete') for v,s in all_jobs)
            phase='probe' if probing else 'train'
            all_claims=[]
            for path in QUEUE.glob('*.task.json'):
                if not path.with_suffix('.exit.json').exists():all_claims.append(read(path))
            claimed={(d['variant'],d['seed']) for d in all_claims}
            used={g for d in active.values() for g in d['gpus']};free=[g for g in range(8) if g not in used]
            candidates=[]
            for v,s in all_jobs:
                if (v,s) in claimed:continue
                f=folder(v,s)
                if not (f/'migrated00128.pt').exists():continue
                if phase=='probe':
                    if (f/'migration_probe.json').exists() and read(f/'migration_probe.json').get('complete'):continue
                    progress=128
                else:
                    state=read(f/'status.json') if (f/'status.json').exists() else {'updates':128}
                    progress=state['updates']
                    if progress>=1024:continue
                candidates.append((progress,v=='Static',v,s))
            if not failed:
                for progress,static,v,s in sorted(candidates):
                    need=1 if static else 2
                    if len(free)<need:continue
                    devices=free[:need];free=free[need:]
                    until=min(1024,((progress//128)+1)*128)
                    ident=f'{phase}_{v}_s{s}_u{until:04d}_{time.time_ns()}'
                    spec=QUEUE/(ident+'.task.json')
                    job=dict(id=ident,action=phase,variant=v,seed=s,until=until,gpus=devices,host=host,created=time.time())
                    write(spec,job)
                    log=(QUEUE/(ident+'.log')).open('ab',buffering=0)
                    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run-task','--spec',str(spec)],cwd=ROOT,
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    log.close();children[str(spec)]=p;active[str(spec)]=job
            gpus=sorted({g for d in active.values() for g in d['gpus']})
            write(QUEUE/f'{host}.active.json',dict(time=time.time(),host=host,gpus=gpus,tasks=list(active.values())))
            complete=not probing and all((folder(v,s)/'complete.json').exists() and read(folder(v,s)/'complete.json').get('complete') for v,s in all_jobs)
            status=dict(time=time.time(),host=host,pid=os.getpid(),started=started,stage='failed' if failed else 'training_complete' if complete else phase,
                training_complete=complete,active=list(active.values()),errors=[read(p) for p in failed],persistent_gpu_manager_separate=True)
            write(QUEUE/f'{host}.status.json',status)
            if complete and not active:
                write(OUT/'training_queue_complete.json',dict(complete=True,time=time.time(),verification_pending=True));return
            if failed and not active:raise RuntimeError('Queue halted at a proven task failure; fill manager continues')
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
        time.sleep(5)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['queue','run-task']);p.add_argument('--spec');args=p.parse_args()
    if args.action=='run-task':sys.exit(run_task(args.spec))
    queue()
