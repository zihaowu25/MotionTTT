"""Finite external stage, queued behind the owned development executor."""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_stability_external as exp
OUT=exp.OUT

def status(stage,**kw):exp.rt.write(OUT/'execution_status.json',dict(stage=stage,pid=os.getpid(),complete=False,**kw))

def run(stage):
    live=[]
    for gpu,(name,rank) in enumerate((n,r) for n in exp.trial.CONFIGS for r in range(4)):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu%8));log=OUT/'logs'/f'{stage}_{name}_{rank}.log';log.parent.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(ROOT/'scripts/gem_stability_external.py'),stage,'--name',name,'--rank',str(rank),'--workers','4']
        with log.open('a') as stream:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        live.append((name,rank,p,log))
    failed=[]
    for name,rank,p,log in live:
        code=p.wait();exp.rt.write(OUT/'processes'/f'{stage}_{name}_{rank}.json',dict(exit_code=code,pid=p.pid,log=str(log)))
        print(stage,name,rank,code,flush=True)
        if code:failed.append((name,rank,code))
    if failed:raise RuntimeError(failed)

def verify(stage):
    p=exp.bound()
    for name in exp.trial.CONFIGS:
        for j in p['jobs']:
            target=OUT/'predictions'/j['track']/name/j['id']/'receipt.json' if stage=='infer' else OUT/'evaluation'/j['track']/name/(j['id']+'.json')
            r=exp.trial.read(target)
            if stage=='infer':
                assert r['labels_read'] is False and r['complete']
                assert r['experiment_binding']['plan_sha']==exp.rt.sha(OUT/'plan.json')
                if r['status'] in ['ready','fallback']:assert exp.rt.sha(target.parent/'body.npz')==r['prediction_sha256']
    exp.rt.write(OUT/(stage+'_verified.json'),dict(complete=True,jobs=len(p['jobs']),methods=4,plan_sha=exp.rt.sha(OUT/'plan.json')))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'executor.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.monotonic()
        try:
            status('waiting_for_development_gpu_release')
            while True:
                p=exp.trial.OUT/'execution_status.json'
                s=exp.trial.read(p) if p.exists() else {}
                if s.get('stage')=='error':raise RuntimeError('Development prerequisite failed')
                if s.get('stage') in ['numerical_complete_visual_pending','accepted']:break
                if time.monotonic()-start>4*3600:raise RuntimeError('Finite dependency wait exceeded four hours')
                time.sleep(30)
            for stage in ['infer','evaluate']:
                status(stage,plan_sha=exp.rt.sha(OUT/'plan.json'))
                if not (OUT/(stage+'_verified.json')).exists():run(stage);verify(stage)
            exp.summarize();status('numerical_complete_visual_pending',elapsed_hours=(time.monotonic()-start)/3600,plan_sha=exp.rt.sha(OUT/'plan.json'))
        except BaseException as e:status('error',error=str(e),traceback=traceback.format_exc());raise
if __name__=='__main__':main()
