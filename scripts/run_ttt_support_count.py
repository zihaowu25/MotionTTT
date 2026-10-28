"""Finite GPU0-3 support-count preparation/inference/evaluation coordinator."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from ttt_horizon_common import read,write,sha
RUN=ROOT/'assets/runs/ttt_support_count_v1'
GPUS={0:'GPU-45ccfd92-0ed2-769b-0c26-0aaaa5027a51',1:'GPU-d154c98b-8cc7-c5a0-84ec-8dd739abbdc8',2:'GPU-02bbe6e3-a140-e597-a715-c9d8cc96c6b4',3:'GPU-f7da9b45-c12d-30b7-8e43-b757cad78051'}
SOURCES=['run_ttt_support_count.py','ttt_support_prepare.py','ttt_support_prepare_qualify.py','ttt_support_infer.py','ttt_support_summary.py','ttt_horizon_evaluate.py','ttt_horizon_common.py']
def env_for(gpu):
    if gpu not in GPUS:raise ValueError('Only physical GPUs0-3 are authorized')
    e=dict(os.environ,CUDA_VISIBLE_DEVICES=GPUS[gpu],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    safe=[ROOT,ROOT.parent/'open-source/DuoMo',ROOT.parent/'open-source/GEM'];e['GIT_CONFIG_COUNT']=str(len(safe))
    for i,p in enumerate(safe):e['GIT_CONFIG_KEY_'+str(i)]='safe.directory';e['GIT_CONFIG_VALUE_'+str(i)]=str(p)
    return e

def prepared(b,c):return RUN/'prepared'/b/c/'receipt.json'
def pred_folder(b,c,n):return RUN/'predictions'/b/c/f'n{n:02d}'
def milestones(n):return sorted({0,3,10,24//n})
def source_map():return {'scripts/'+s:sha(ROOT/'scripts'/s) for s in SOURCES}
def verify_protocol():
    p=read(RUN/'protocol.json');assert p['source_files']==source_map(),'Execution sources changed: explicit migration required'
    assert p['design_sha256']==sha(RUN/'design.json') and p['panel_sha256']==sha(RUN/'panel.json')
    assert p['input_review_sha256']==sha(RUN/'input_visual_review.json')
    for b,v in p['weights'].items():assert sha(v['path'])==v['sha256']
    return p

def valid_metric(path,folder,k,case):
    if not path.exists():return False
    r=read(folder/f'k{k:02d}.json');m=read(path)
    assert r['prediction_sha256']==sha(folder/f'k{k:02d}.npz')
    assert m['prediction_sha256']==r['prediction_sha256'] and m['prediction_receipt_sha256']==sha(folder/f'k{k:02d}.json')
    assert m['case_sha256']==sha(case) and m['evaluator_sha256']==sha(ROOT/'scripts/ttt_horizon_evaluate.py')
    return True

def task(stage,b,c,gpu,n=None):
    case=RUN/'cases'/(c+'.json');out=RUN/('prepared' if stage=='prepare' else 'predictions')/b/c
    if n is not None:out/=f'n{n:02d}'
    out.mkdir(parents=True,exist_ok=True);lock=(out/'executor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    log=out/'execution.log';record=out/'execution.json';old=read(record) if record.exists() else {}
    if old.get('complete'):
        if stage=='infer':
            verify_protocol()
            for k in milestones(n):assert valid_metric(RUN/'evaluation'/b/c/f'n{n:02d}'/f'k{k:02d}.json',out,k,case)
        else:assert prepared(b,c).exists()
        print('VERIFIED_COMPLETE',stage,b,c,n,flush=True);return
    info=dict(complete=False,stage=stage,backbone=b,case=c,N=n,physical_gpu=gpu,gpu_uuid=GPUS[gpu],pid=os.getpid(),started=time.time())
    write(record,info);env=env_for(gpu)
    with log.open('a') as h:
        if stage=='prepare':
            cmd=[sys.executable,str(ROOT/'scripts/ttt_support_prepare.py'),'--backbone',b,'--case',c,'--device','cuda:0','--output-root',str(RUN)]
            p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),));info['preparation_returncode']=p.returncode;write(record,info)
            if p.returncode:raise RuntimeError('Support preparation failed: '+str(log))
            assert prepared(b,c).exists()
        else:
            protocol=verify_protocol();assert sha(prepared(b,c))==protocol['prepared_receipts'][b+'/'+c], 'Prepared input seal changed';info['protocol_sha256']=sha(RUN/'protocol.json')
            cmd=[sys.executable,str(ROOT/'scripts/ttt_support_infer.py'),'--backbone',b,'--case-json',str(case),'--prepared-receipt',str(prepared(b,c)),'--supports',str(n),'--output',str(out),'--device','cuda:0','--chunk-size','2']
            r=out/'online_receipt.json'
            if not (r.exists() and read(r).get('complete')):
                p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),));info['online_returncode']=p.returncode;write(record,info)
                if p.returncode:raise RuntimeError('Online worker failed: '+str(log))
            rr=read(r);assert rr['complete'] and not rr.get('labels_read_online',False)
            info['actual_updates']=rr.get('actual_updates');info['online_failure']=rr.get('failure');info['evaluation_returncodes']={}
            for k in milestones(n):
                output=RUN/'evaluation'/b/c/f'n{n:02d}'/f'k{k:02d}.json'
                if valid_metric(output,out,k,case):info['evaluation_returncodes'][str(k)]='verified';continue
                cmd=[sys.executable,str(ROOT/'scripts/ttt_horizon_evaluate.py'),'--case-json',str(case),'--folder',str(out),'--step',str(k),'--backbone',b,'--device','cuda:0','--output',str(output)]
                p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),));info['evaluation_returncodes'][str(k)]=p.returncode;write(record,info)
                if p.returncode:raise RuntimeError('Offline evaluator failed: '+str(log))
                assert valid_metric(output,out,k,case)
        info.update(complete=True,ended=time.time(),seconds=time.time()-info['started']);write(record,info)
    print('TASK_COMPLETE',stage,b,c,n,round(info['seconds'],1),flush=True)

def seal():
    panel=read(RUN/'panel.json');review=read(RUN/'input_visual_review.json');assert review['approved'] and review['actual_image_inspection']
    assert review['panel_sha256']==sha(RUN/'panel.json')
    for sheet in review['sheets']:assert sheet['sha256']==sha(sheet['path']) and sheet['actual_image_inspection']
    checks={}
    for b in ['duomo','genmo']:
        f=RUN/'preflight'/b/'verification.json';v=read(f);assert v['passed'];checks[b]=sha(f)
    from run_ttt_horizon import formal_weights
    value=dict(schema='ttt_support_execution_v1',design_sha256=sha(RUN/'design.json'),panel_sha256=sha(RUN/'panel.json'),input_review_sha256=sha(RUN/'input_visual_review.json'),source_files=source_map(),source_commit=subprocess.check_output(['git','-c','safe.directory='+str(ROOT),'rev-parse','HEAD'],text=True).strip(),preflight=checks,weights={b:dict(path=str(w),sha256=sha(w)) for b,w,_ in formal_weights()},gpu_uuids=GPUS,max_independent_processes_per_gpu=2,parallelism='Independent per-case processes with separate W, not DDP; actual slot occupancy is logged',cost_interpretation='Shared-GPU wall time is scheduled throughput, not dedicated-card latency',created=time.time())
    for b in ['duomo','genmo']:
        for c in panel['cases']:
            p=prepared(b,c['name']);assert p.exists();value.setdefault('prepared_receipts',{})[b+'/'+c['name']]=sha(p)
    path=RUN/'protocol.json'
    if path.exists():value['created']=read(path)['created'];assert read(path)==value,'Sealed protocol differs'
    else:write(path,value)
    print('EXECUTION_PROTOCOL_SEALED',sha(path),flush=True)

def coordinate(stage,limit=None,gpus=(2,3)):
    assert gpus and set(gpus)<=set(GPUS)
    RUN.mkdir(parents=True,exist_ok=True);lock=(RUN/(stage+'_coordinator.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if stage=='infer':verify_protocol()
    panel=read(RUN/'panel.json');jobs=[]
    # Alternate backbone/case to keep source coverage balanced as work completes.
    for c in panel['cases']:
        for b in ['duomo','genmo']:
            for n in ([None] if stage=='prepare' else [1,2,4,8]):jobs.append((b,c['name'],n))
    if limit is not None:jobs=jobs[:limit]
    def done(job):
        b,c,n=job;p=(RUN/('prepared' if stage=='prepare' else 'predictions')/b/c)
        if n is not None:p/=f'n{n:02d}'
        q=p/'execution.json';return q.exists() and read(q).get('complete',False)
    pending=[j for j in jobs if not done(j)];active={};failures=[];started=time.time();stopping=[False]
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *args:stopping.__setitem__(0,True))
    logs=RUN/'executor_logs';logs.mkdir(exist_ok=True)
    while pending or active:
        for gpu,item in list(active.items()):
            rc=item['process'].poll()
            if rc is None:continue
            item['handle'].close();job=item['job']
            if rc or not done(job):failures.append(dict(job=job,returncode=rc,log=item['log']));stopping[0]=True
            del active[gpu]
        if not stopping[0]:
            slots_path=RUN/(stage+'_gpu_slots.json')
            control=read(slots_path) if slots_path.exists() else {'gpus':gpus}
            slots=control['gpus'];capacity=int(control.get('slots_per_gpu',1))
            assert slots and set(slots)<=set(GPUS) and 1<=capacity<=2, 'Unauthorized GPU slot'
            for gpu,slot in [(g,s) for g in slots for s in range(capacity)]:
                slot_key=f'{gpu}:{slot}'
                if slot_key in active or not pending:continue
                job=pending.pop(0);b,c,n=job;name=f'{stage}__{b}__{c}'+('' if n is None else f'__N{n:02d}')
                path=logs/(name+'.log');h=path.open('a')
                cmd=[sys.executable,str(Path(__file__)),'--task','--stage',stage,'--backbone',b,'--case',c,'--gpu',str(gpu)]
                if n is not None:cmd+=['--supports',str(n)]
                p=subprocess.Popen(cmd,cwd=ROOT,env=env_for(gpu),stdout=h,stderr=subprocess.STDOUT)
                active[slot_key]=dict(physical_gpu=gpu,slot=slot,job=job,process=p,handle=h,log=str(path),pid=p.pid,started=time.time())
        status=dict(stage=stage,complete=not pending and not active and not failures,completed=sum(done(j) for j in jobs),total=len(jobs),pending=len(pending),active={str(g):{k:v for k,v in it.items() if k not in ['process','handle']} for g,it in active.items()},failures=failures,stopping=stopping[0],updated=time.time(),elapsed_seconds=time.time()-started,allowed_physical_gpus=sorted(GPUS))
        write(RUN/(stage+'_status.json'),status)
        if stopping[0] and not active:break
        if pending or active:time.sleep(10)
    status.update(ended=time.time());write(RUN/(stage+'_execution_complete.json'),status)
    if failures:raise RuntimeError('Finite stage failed; see status, preserve state and debug')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['prepare','infer']);ap.add_argument('--run',action='store_true');ap.add_argument('--seal',action='store_true');ap.add_argument('--task',action='store_true');ap.add_argument('--backbone',choices=['duomo','genmo']);ap.add_argument('--case');ap.add_argument('--gpu',type=int);ap.add_argument('--supports',type=int,choices=[1,2,4,8]);ap.add_argument('--limit',type=int);ap.add_argument('--gpus',default='2,3');args=ap.parse_args()
    if args.seal:seal()
    elif args.task:task(args.stage,args.backbone,args.case,args.gpu,args.supports)
    elif args.run:coordinate(args.stage,args.limit,tuple(int(g) for g in args.gpus.split(',')))
    else:ap.error('Choose --seal, --run or --task')
if __name__=='__main__':main()
