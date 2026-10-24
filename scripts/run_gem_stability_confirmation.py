"""Finite, resumable eight-GPU full-development confirmation executor."""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_stability_confirmation as trial
OUT=trial.OUT

def status(stage,**extra):trial.rt.write(OUT/'execution_status.json',dict(stage=stage,pid=os.getpid(),complete=False,**extra))

def run_stage(stage):
    live=[]
    for index,(name,rank) in enumerate((n,r) for n in trial.CONFIGS for r in range(4)):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index%8));path=OUT/'logs'/f'{stage}_{name}_{rank}.log';path.parent.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(ROOT/'scripts/gem_stability_confirmation.py'),stage,'--name',name,'--rank',str(rank),'--workers','4']
        with path.open('a') as stream:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        live.append((name,rank,p,path))
    errors=[]
    for name,rank,p,path in live:
        code=p.wait();trial.rt.write(OUT/'processes'/f'{stage}_{name}_{rank}.json',dict(exit_code=code,pid=p.pid,log=str(path),stage=stage))
        print(stage,name,rank,'exit',code,flush=True)
        if code:errors.append((name,rank,code,str(path)))
    if errors:raise RuntimeError(errors)

def verify(stage):
    plan=trial.bound_plan()
    for name in trial.CONFIGS:
        folder=OUT/('inference' if stage=='infer' else 'evaluation')/name
        records=[trial.read(p) for p in folder.glob('*.json')]
        assert len(records)==len(plan['evaluation_ids'])
        assert {r['id'] for r in records}==set(plan['evaluation_ids'])
        for r in records:
            assert r['labels_read'] is False
            assert r['status'] in ['complete','input_failure']
            assert r['binding']['plan_sha']==trial.rt.sha(OUT/'plan.json')
            if r['status']=='complete':assert trial.rt.sha(OUT/'predictions'/name/r['id']/'body.npz')==r['prediction']['prediction_sha256']
    trial.rt.write(OUT/(stage+'_verified.json'),dict(complete=True,conditions=len(plan['evaluation_ids']),methods=4,plan_sha=trial.rt.sha(OUT/'plan.json')))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'executor.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic();trial.bound_plan();trial.reuse()
        try:
            for stage in ['infer','evaluate']:
                status(stage,plan_sha=trial.rt.sha(OUT/'plan.json'))
                if not (OUT/(stage+'_verified.json')).exists():run_stage(stage);verify(stage)
            trial.summarize();status('numerical_complete_visual_pending',elapsed_hours=(time.monotonic()-start)/3600,plan_sha=trial.rt.sha(OUT/'plan.json'))
        except BaseException as e:
            status('error',error=str(e),traceback=traceback.format_exc());raise
if __name__=='__main__':main()
