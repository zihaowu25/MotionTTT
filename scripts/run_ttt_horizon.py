"""Finite two-GPU coordinator for the sealed TTT update-horizon diagnostic."""
import argparse,collections,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from ttt_horizon_common import read,write,sha,digest
RUN=ROOT/'assets/runs/ttt_horizon_v1'
BACKBONES=['duomo','genmo']
GPUS=[2,3]
GPU_UUIDS={2:'GPU-02bbe6e3-a140-e597-a715-c9d8cc96c6b4',3:'GPU-f7da9b45-c12d-30b7-8e43-b757cad78051'}
SOURCE_NAMES=['ttt_horizon_common.py','ttt_horizon_duomo.py','ttt_horizon_genmo.py','ttt_horizon_panel.py','ttt_horizon_evaluate.py','ttt_horizon_summary.py','run_ttt_horizon.py']
def source_map():return {'scripts/'+n:sha(ROOT/'scripts'/n) for n in SOURCE_NAMES}
def env_for(gpu):
    assert gpu in GPUS
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU_UUIDS[gpu],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1',
             GIT_CONFIG_COUNT='3',GIT_CONFIG_KEY_0='safe.directory',GIT_CONFIG_VALUE_0=str(ROOT),
             GIT_CONFIG_KEY_1='safe.directory',GIT_CONFIG_VALUE_1=str(ROOT.parent/'open-source/DuoMo'),
             GIT_CONFIG_KEY_2='safe.directory',GIT_CONFIG_VALUE_2=str(ROOT.parent/'open-source/GEM'))
    return env
def approved():
    panel=read(RUN/'panel.json');review=read(RUN/'visual_audit/review.json')
    assert review['approved'] and review['actual_image_inspection'] and review['panel_sha256']==sha(RUN/'panel.json')
    export=read(RUN/'visual_audit/export.json');assert review['export_sha256']==sha(RUN/'visual_audit/export.json')
    for s in export['sheets']:assert review['sheets'][s['case']]==sha(s['path'])
    assert len(panel['cases'])==24
    return panel
def prepare():
    if (RUN/'protocol.json').exists():
        verify_protocol();approved();print('EXISTING_PROTOCOL_VERIFIED',flush=True);return
    panel=approved()
    checks={}
    for b in BACKBONES:
        p=RUN/'preflight'/b/('verification.json' if b=='duomo' else 'comparison.json');v=read(p);assert v.get('passed'),('Preflight incomplete',b)
        worker_sha=v.get('worker_source_sha256',v.get('source_sha256'));common_sha=v.get('common_source_sha256',v.get('common_sha256'))
        assert worker_sha==sha(ROOT/'scripts'/f'ttt_horizon_{b}.py'),('Worker differs from preflight',b,worker_sha)
        assert common_sha==sha(ROOT/'scripts/ttt_horizon_common.py'),('Common differs from preflight',b)
        checks[b]=sha(p)
    assert read(RUN/'preflight/metric_identity_receipt.json')['passed']
    p=dict(version='ttt_horizon_v1',panel_sha256=sha(RUN/'panel.json'),review_sha256=sha(RUN/'visual_audit/review.json'),
      source_files=source_map(),source_commit=subprocess.check_output(['git','-c','safe.directory='+str(ROOT),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      gpu_ids=GPUS,gpu_uuids=GPU_UUIDS,initial_gpu_assignment={'2':'duomo','3':'genmo'},reserved_gpu_ids=[0,1],
      formal_weights={b:{'path':str(f),'sha256':sha(f),'receipt':str(r),'receipt_sha256':sha(r)} for b,f,r in formal_weights()},
      seed=11,formal_updates=1024,training_inner_steps=3,first_horizon=100,increment=10,max_k=1000,
      optimizer='plain SGD, original constant LR, no cap/clipping',inner_lr={'duomo':.006968142606265848,'genmo':.03},sampling_steps=50,supports=2,
      stop_rules=dict(main_increase_over_prior_best_mm=1.,clear_increase_over_k0_mm=1.,case_severe_increase_over_k0_mm=5.,severe_rate_threshold=.05,consecutive_checks=2,thresholds_are_engineering_not_significance=True),
      preflight=checks,metric_preflight_sha256=sha(RUN/'preflight/metric_identity_receipt.json'),
      label_boundary='Online workers cannot read labels; separate evaluator reads sealed predictions. GT stopping is offline diagnostic, not deployment selection.',
      mandatory_domain_coverage={'bedlam_cases':16,'bedlam_sources':15,'emdb_cases':8,'emdb_subjects':8},created=time.time())
    if (RUN/'protocol.json').exists():assert read(RUN/'protocol.json')==p,'Protocol already exists; use existing seal rather than reseal'
    write(RUN/'protocol.json',p);print('PROTOCOL_SEALED',sha(RUN/'protocol.json'),flush=True)
def formal_weights():
    d=ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/training/similarity_historical_seed11_n1024'
    g=ROOT/'assets/runs/gem_meta_formal_v1/training/seed11'
    return [('duomo',d/'final.pt',d/'receipt.json'),('genmo',g/'final.pt',g/'final.complete.json')]
def verify_protocol():
    p=read(RUN/'protocol.json');assert p['source_files']==source_map(),'Execution source changed'
    assert p['panel_sha256']==sha(RUN/'panel.json') and p['review_sha256']==sha(RUN/'visual_audit/review.json')
    assert p['gpu_ids']==GPUS
    for w in p['formal_weights'].values():assert sha(w['path'])==w['sha256'] and sha(w['receipt'])==w['receipt_sha256'],'Formal basis changed'
    return p
def valid_metric(path,folder,k,case=None):
    if not path.exists():return False
    m=read(path);r=read(folder/f'k{k:02d}.json')
    assert m['prediction_sha256']==r['prediction_sha256'] and m['prediction_receipt_sha256']==sha(folder/f'k{k:02d}.json')
    assert m['evaluator_sha256']==sha(ROOT/'scripts/ttt_horizon_evaluate.py')
    assert sha(folder/f'k{k:02d}.npz')==r['prediction_sha256'],'Immutable prediction changed'
    if case is not None:assert m['case_sha256']==sha(case),'Case identity changed'
    return True
def task(b,name,target,gpu):
    assert gpu in GPUS;verify_protocol()
    folder=RUN/'predictions'/b/name;folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    case=RUN/'cases'/(name+'.json')
    panel=read(RUN/'panel.json');assert read(case)==next(c for c in panel['cases'] if c['name']==name),'Case differs from sealed panel'
    env=env_for(gpu);begin=time.time()
    record=folder/f'execution_k{target:04d}.json'
    if record.exists():
        old=read(record)
        if old['complete']:
            for k in range(0,target+1,10):assert valid_metric(RUN/'evaluation'/b/name/f'k{k:02d}.json',folder,k,case)
            print('VERIFIED_TASK_EXISTS',b,name,target,flush=True);return
    receipt=folder/'online_receipt.json';run_online=True
    if receipt.exists():
        r=read(receipt)
        run_online=not(r['complete'] and r['target_k']>=target)
    log=folder/f'execution_k{target:04d}.log'
    info=dict(backbone=b,case=name,target_k=target,gpu=gpu,pid=os.getpid(),started=begin,protocol_sha256=sha(RUN/'protocol.json'),complete=False)
    write(record,info)
    with log.open('a') as h:
        if run_online:
            result=subprocess.run([sys.executable,str(ROOT/'scripts'/f'ttt_horizon_{b}.py'),'--case-json',str(case),'--output',str(folder),'--target-k',str(target),'--device','cuda:0'],cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            info['online_returncode']=result.returncode;write(record,info)
            if result.returncode:raise RuntimeError('Online worker failed: '+str(log))
        r=read(receipt);assert r['complete'] and r['target_k']>=target and not r['labels_read_online']
        info['actual_updates']=r['actual_updates'];info['online_failure']=r['failure'];info['evaluation']={}
        for k in range(0,target+1,10):
            output=RUN/'evaluation'/b/name/f'k{k:02d}.json'
            if valid_metric(output,folder,k,case):info['evaluation'][str(k)]='verified';continue
            result=subprocess.run([sys.executable,str(ROOT/'scripts/ttt_horizon_evaluate.py'),'--case-json',str(case),'--folder',str(folder),'--step',str(k),'--backbone',b,'--device','cuda:0','--output',str(output)],cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            info['evaluation'][str(k)]=result.returncode;write(record,info)
            if result.returncode:raise RuntimeError('Post-seal evaluator failed: '+str(log))
            assert valid_metric(output,folder,k,case)
    info.update(complete=True,ended=time.time(),seconds=time.time()-begin);write(record,info)
    print('TASK_COMPLETE',b,name,target,round(info['seconds'],1),flush=True)
def task_done(b,name,target):
    path=RUN/'predictions'/b/name/f'execution_k{target:04d}.json'
    return path.exists() and read(path)['complete']
def wait_for_orphans():
    while True:
        busy=[]
        for p in RUN.glob('predictions/*/*/worker.lock'):
            f=p.open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:busy.append(str(p.parent))
            finally:f.close()
        if not busy:return
        write(RUN/'status.json',dict(stage='waiting_for_existing_workers',complete=False,workers=busy,updated=time.time()))
        print('WAIT_EXISTING_WORKERS',busy,flush=True);time.sleep(10)
def coordinate():
    import ttt_horizon_summary as summary
    lock=(RUN/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=verify_protocol();panel=approved();cases=panel['cases'];wait_for_orphans()
    stop_requested=[False]
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *args:stop_requested.__setitem__(0,True))
    history=RUN/'execution_events.jsonl';active={};errors=[];start=time.time();logger=None
    try:
        import wandb
        logger=wandb.init(entity='zihao-wu',project='MotionTTT',name='TTT horizon seed11',id='ttt-horizon-v1',resume='allow',dir=str(RUN),settings=wandb.Settings(init_timeout=30),config={'protocol_sha256':sha(RUN/'protocol.json'),'GT_assisted_offline_stopping':True})
    except Exception as exc:
        write(RUN/'wandb_status.json',dict(online=False,error_type=type(exc).__name__,local_records_complete=True))
    terminal={}
    while True:
        verify_protocol();snapshot=summary.summarize(RUN)
        # Compatible summary must expose fixed-panel common K and extension decision.
        models=snapshot['models'];targets={}
        for b in BACKBONES:
            model=models[b];k=model.get('last_common_k',-1)
            if model.get('complete',False):terminal[b]=model;continue
            targets[b]=100 if k<100 else min(1000,k+10)
        for gpu,job in list(active.items()):
            if job['process'].poll() is None:continue
            rc=job['process'].returncode;job['handle'].close()
            event={k:v for k,v in job.items() if k not in ['process','handle']};event.update(exit_code=rc,ended=time.time())
            with history.open('a') as f:f.write(json.dumps(event)+'\n')
            del active[gpu]
            if rc:errors.append(event)
            print('TASK_EXIT',event,flush=True)
        if errors:
            write(RUN/'status.json',dict(stage='error_waiting_for_active_tasks',complete=False,errors=errors,active={g:{k:v for k,v in j.items() if k not in ['process','handle']} for g,j in active.items()},updated=time.time()))
            if not active:raise RuntimeError('Finite executor stopped after task errors')
            time.sleep(1);continue
        if stop_requested[0]:
            if not active:break
            time.sleep(1);continue
        busy={(j['backbone'],j['case']) for j in active.values()}
        pending={b:[c for c in cases if not task_done(b,c['name'],t) and (b,c['name']) not in busy] for b,t in targets.items()}
        for gpu in GPUS:
            if gpu in active:continue
            preferred='duomo' if gpu==2 else 'genmo'
            choices=[preferred]+[b for b in BACKBONES if b!=preferred]
            b=next((b for b in choices if pending.get(b)),None)
            if b is None:continue
            c=pending[b].pop(0);t=targets[b]
            out=RUN/'controller_logs'/f'{b}_{c["name"]}_k{t:04d}.log';out.parent.mkdir(exist_ok=True)
            h=out.open('a')
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--task','--backbone',b,'--case',c['name'],'--target-k',str(t),'--gpu',str(gpu)],cwd=ROOT,env=env_for(gpu),stdout=h,stderr=subprocess.STDOUT)
            active[gpu]=dict(process=proc,handle=h,pid=proc.pid,backbone=b,case=c['name'],target_k=t,gpu=gpu,started=time.time())
            print('TASK_STARTED',b,c['name'],t,gpu,proc.pid,flush=True)
        state=dict(stage='running' if targets or active else 'diagnostic_complete',complete=not targets and not active,started=start,updated=time.time(),
                   targets=targets,models={b:{k:m.get(k) for k in ['last_common_k','stop_extension','complete','first_confirmed_degradation_k']} for b,m in models.items()},
                   active={str(g):{k:v for k,v in j.items() if k not in ['process','handle']} for g,j in active.items()},errors=errors,protocol_sha256=sha(RUN/'protocol.json'))
        write(RUN/'status.json',state)
        if logger:
            logger.log({b+'/common_k':m.get('last_common_k',-1) for b,m in models.items()})
        if state['complete']:
            write(RUN/'execution_complete.json',dict(**state,ended=time.time(),acceptance_pending=True));break
        time.sleep(5)
    if logger:logger.finish()
    if stop_requested[0]:write(RUN/'interrupted.json',dict(complete=False,signal_requested=True,checkpoints_preserved=True,updated=time.time()))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--task',action='store_true')
    ap.add_argument('--backbone',choices=BACKBONES);ap.add_argument('--case');ap.add_argument('--target-k',type=int);ap.add_argument('--gpu',type=int)
    args=ap.parse_args()
    if args.prepare:prepare()
    elif args.task:task(args.backbone,args.case,args.target_k,args.gpu)
    elif args.run:coordinate()
    else:ap.error('Choose --prepare, --run or --task')
if __name__=='__main__':main()

