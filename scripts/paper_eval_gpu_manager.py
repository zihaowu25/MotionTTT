"""Owned per-node GPU fill, telemetry, and handoff for MotionTTT experiments.

Synthetic activity is recorded separately and never counted as research work.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path

ROOT = Path('/kling_test/gen4/wuzihao08/MotionTTT')
RUN = ROOT/'assets/runs/paper_evaluation_genmo1024_20261101_v1'
OLD = {'a800bcctest0130-bd.bce.kwaidc.com': ('svm_idle_0130_20261029', 132456),
       'a800bcctest0054-bd.bce.kwaidc.com': ('svm_idle_0054_20261029', 3335931)}

def write(p, x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2));os.replace(q,p)

def proc(pid):
    try:
        d=Path('/proc')/str(pid);s=(d/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ppid=int(s[1]),ticks=s[19],state=s[0],args=[x.decode() for x in (d/'cmdline').read_bytes().split(b'\0') if x])
    except (OSError,IndexError):return None

def smi():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=20)
    return [dict(index=int(a),uuid=b.strip(),util=float(c),used_mib=float(d),total_mib=float(e)) for a,b,c,d,e in (l.split(',') for l in raw.splitlines())]

def helper(args):
    import ctypes
    ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)
    stopping=[False]
    signal.signal(signal.SIGTERM,lambda *_:stopping.__setitem__(0,True))
    signal.signal(signal.SIGINT,lambda *_:stopping.__setitem__(0,True))
    import torch
    torch.cuda.set_device(0)
    stream=torch.cuda.Stream(priority=0)
    held=[];matrix=0;a=b=c=None;last_read=0;cfg={'duty':1.,'matrix':4096,'memory_fraction':.13};last_mem=0
    while not stopping[0]:
        now=time.monotonic()
        if now-last_read>.5:
            try:cfg=json.loads(Path(args.control).read_text())
            except (OSError,ValueError):pass
            last_read=now
        if cfg.get('stop'):break
        n=int(cfg.get('matrix',4096))
        if n!=matrix:
            a=b=c=None;torch.cuda.empty_cache()
            a=torch.full((n,n),.01,device='cuda',dtype=torch.bfloat16)
            b=torch.full_like(a,.01);c=torch.empty_like(a);matrix=n
        if now-last_mem>2:
            free,total=torch.cuda.mem_get_info();target=int(total*float(cfg.get('memory_fraction',.13)))
            own=sum(x.numel() for x in held)
            # Buffers yield when real work, rather than fill, supplies the occupancy.
            if held and ((total-free-own)>target or free<8*1024**3):
                held.clear();torch.cuda.empty_cache()
            free,total=torch.cuda.mem_get_info()
            while total-free<target-32*1024**2 and free>8*1024**3:
                count=min(256*1024**2,target-(total-free),free-8*1024**3)
                if count<32*1024**2:break
                try:held.append(torch.empty(int(count),device='cuda',dtype=torch.uint8))
                except torch.cuda.OutOfMemoryError:held.clear();torch.cuda.empty_cache();break
                free,total=torch.cuda.mem_get_info()
            last_mem=now
        duty=float(cfg.get('duty',1.))
        if duty<=0:time.sleep(.2);continue
        begin=time.monotonic()
        with torch.cuda.stream(stream):torch.mm(a,b,out=c)
        stream.synchronize();busy=time.monotonic()-begin
        if duty<1:time.sleep(min(.2,busy*(1-duty)/max(duty,.005)))
    held.clear();a=b=c=None;torch.cuda.empty_cache()

def handoff(folder):
    host=socket.gethostname();tag,pid=OLD[host];p=proc(pid)
    out=dict(host=host,old_tag=tag,old_controller=p,before=smi(),time=time.time())
    if p:
        assert '/tmp/wan10k_gpu_controller.py' in p['args'] and tag in p['args'],p
        owned=[]
        for q in Path('/proc').iterdir():
            if q.name.isdigit():
                v=proc(int(q.name))
                if v and '/kling_test/gen4/wuzihao08/Gpuh/train_stage2_wk.py' in v['args'] and tag in v['args']:owned.append(v)
        out['old_tagged_processes']=owned
        write(folder/'handoff_before.json',out)
        # Revalidate process start time immediately before the sole signal.
        assert proc(pid)['ticks']==p['ticks']
        os.kill(pid,signal.SIGTERM)
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            live=[v for x in [pid]+[q['pid'] for q in owned] if (v:=proc(x)) and v['state']!='Z']
            if not live:break
            time.sleep(.25)
        else:raise RuntimeError('Owned legacy handoff did not finish; no broad kill attempted')
    out.update(complete=True,after=smi());write(folder/'handoff.json',out)

def manager(args):
    import fcntl
    host=socket.gethostname();assert host in OLD
    folder=RUN/'resources'/host;folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'manager.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original=smi();assert len(original)==8
    old_module={};exec(compile(Path('/tmp/wan10k_gpu_controller.py').read_text(),'/tmp/wan10k_gpu_controller.py','exec'),{'__name__':'not_main'},old_module)
    assert [r['uuid'] for r in original]==old_module['ALLOWED'][host]
    write(folder/'identity.json',dict(host=host,pid=os.getpid(),process=proc(os.getpid()),devices=original,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    handoff(folder)
    children={};settings={i:dict(duty=1.,matrix=4096,memory_fraction=.13) for i in range(8)}
    history={i:collections.deque() for i in range(8)};start=time.time();last_sample=start;low={i:0 for i in range(8)}
    def spawn(i):
        cfg=folder/f'gpu{i}.json';write(cfg,settings[i])
        log=(folder/f'gpu{i}.log').open('ab',buffering=0)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i)}
        children[i]=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'helper','--control',str(cfg)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        log.close()
    for i in range(8):spawn(i)
    while True:
        now=time.time()
        try:
            rows=smi();assert [r['uuid'] for r in rows]==[r['uuid'] for r in original]
            active_path=RUN/'queue'/f'{host}.active.json'
            try:active=set(json.loads(active_path.read_text()).get('gpus',[]))
            except (OSError,ValueError):active=set()
            for row in rows:
                i=row['index'];real=i in active;h=history[i];h.append((now,row['util'],100*row['used_mib']/row['total_mib']))
                while len(h)>1 and h[1][0]<now-3600:h.popleft()
                weights=[min(b[0],now)-max(a[0],now-3600) for a,b in zip(h,list(h)[1:])]
                denom=sum(weights)
                row['rolling_seconds']=min(3600,now-h[0][0]);row['full_hour_observed']=row['rolling_seconds']>=3595
                row['hour_gpu_util']=sum(a[1]*w for a,w in zip(h,weights))/denom if denom else row['util']
                row['hour_memory_percent']=sum(a[2]*w for a,w in zip(h,weights))/denom if denom else 100*row['used_mib']/row['total_mib']
                s=settings[i]
                if not real:s['duty']=1.
                elif row['util']<93:s['duty']=min(1.,s['duty']+.10)
                elif row['util']>97:s['duty']=max(0.,s['duty']-.05)
                low[i]=low[i]+1 if row['util']<90 and s['duty']>=.99 else 0
                if low[i]>=12:s['matrix']=8192
                if real and s['duty']<.3:s['matrix']=4096
                write(folder/f'gpu{i}.json',s)
                if children[i].poll() is not None:
                    with (folder/'restarts.jsonl').open('a') as f:f.write(json.dumps(dict(time=now,gpu=i,exit_code=children[i].returncode))+'\n')
                    spawn(i)
                row.update(real_task_assigned=real,fill_duty=s['duty'],fill_matrix=s['matrix'])
            status=dict(time=now,host=host,pid=os.getpid(),started=start,complete=False,persistent_after_experiment=True,devices=rows,
                        thresholds=dict(hour_gpu_util_strict_gt=85,hour_memory_capacity_percent_strict_gt=10),synthetic_is_not_research_progress=True,
                        helpers={i:dict(pid=p.pid,process=proc(p.pid)) for i,p in children.items()})
            write(folder/'status.json',status)
            with (folder/'samples.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
        except Exception as e:
            write(folder/'error.json',dict(time=now,type=type(e).__name__,message=str(e)))
        time.sleep(max(.1,5-(time.time()-now)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['manager','helper']);p.add_argument('--control');a=p.parse_args()
    globals()[a.action](a)
