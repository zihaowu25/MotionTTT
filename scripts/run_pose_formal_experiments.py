"""Finite authorized paper experiments with an explicit actual-image review gate."""
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PYTHON=ROOT/'assets/environments/pilot/bin/python'

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['pipeline','fixed','summarize']);p.add_argument('--run-id',required=True)
    x=p.parse_args();os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    from motionttt.pose_recovery.runtime import OUT, gate,write,adapter,config
    from motionttt.runtime import sha256_file
    OUT.mkdir(parents=True,exist_ok=True);logs=OUT/'logs';logs.mkdir(exist_ok=True)
    def status(stage,**extra):write(OUT/'execution_status.json',dict(stage=stage,complete=False,pid=os.getpid(),time_unix=time.time(),**extra))
    def execute(tasks):
        pending=list(tasks); active=[]; exits={}
        while pending or active:
            occupied={g for _,_,_,g in active}
            for gpu in range(8):
                if pending and gpu not in occupied:
                    name,args=pending.pop(0); gate();env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                    log=(logs/(name+'.log')).open('a');child=subprocess.Popen([str(PYTHON),'-u',*args,'--run-id',x.run_id],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    active.append((name,child,log,gpu));write(logs/(name+'.process.json'),dict(pid=child.pid,gpu=gpu,args=args,exit_code=None))
            finished=[]
            for name,child,log,gpu in active:
                code=child.poll()
                if code is None:continue
                log.close();exits[name]=code;f=logs/(name+'.process.json');rec=json.loads(f.read_text());rec.update(exit_code=code,finished_unix=time.time());write(f,rec);finished.append((name,child,log,gpu))
                if code:
                    cancelled=[]
                    for other,proc,stream,card in active:
                        if proc.poll() is None:proc.terminate()
                    for other,proc,stream,card in active:
                        if proc.poll() is None:
                            try:proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:proc.kill();proc.wait()
                        stream.close()
                        record=json.loads((logs/(other+'.process.json')).read_text())
                        record.update(exit_code=proc.returncode,finished_unix=time.time(),cancelled_after_peer_failure=other!=name)
                        write(logs/(other+'.process.json'),record)
                        if other!=name:cancelled.append(dict(name=other,pid=proc.pid,exit_code=proc.returncode))
                    status('failed',failed_job=name,exit_code=code,active_pids=[],cancelled=cancelled)
                    raise RuntimeError(f'{name} failed: inspect {logs/(name+".log")}')
            active=[j for j in active if j not in finished]
            write(OUT/'queue_status.json',dict(active=[dict(name=n,pid=c.pid,gpu=g) for n,c,_,g in active],pending=len(pending),exits=exits))
            if active:time.sleep(10)
        return exits
    def command(stage):
        result=subprocess.run([str(PYTHON),'scripts/occluded_pose_ttt.py',stage,'--run-id',x.run_id],cwd=ROOT,check=True)
    def fixed():
        import torch
        a=adapter()
        for mode in ('similarity','full2d','translation'):
            folder=OUT/'training'/('fixed_'+mode);folder.mkdir(parents=True,exist_ok=True)
            cfg=dict(config(mode+'_historical',11,1),name='fixed_'+mode,training_mode='fixed',offline_learning=False,presentations=0)
            binding=dict(plan_sha256=sha256_file(OUT/'plan.json'),index_sha256=sha256_file(OUT/'episode_index.json'))
            if (folder/'receipt.json').exists():
                rec=json.loads((folder/'receipt.json').read_text());assert rec['checkpoint_sha256']==sha256_file(folder/'final.pt') and rec['binding']==binding;continue
            state=dict(config=cfg,binding=binding,basis=a.basis.detach().cpu(),static=None,step=0,trace=[])
            torch.save(state,folder/'final.pt');write(folder/'receipt.json',dict(complete=True,debug_only=False,config=cfg,binding=binding,checkpoint_sha256=sha256_file(folder/'final.pt'),optimizer_updates=0,offline_learning=False))
        a.close()
    if x.stage=='fixed':fixed();return
    if x.stage=='summarize':
        from motionttt.pose_recovery.statistics import summarize
        print(summarize());return
    with (OUT/'executor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=gate();assert not plan['debug_only']
        status('preparing_formal_inputs',conditions=len(plan['jobs']))
        execute([(f'prepare_{i}',['scripts/occluded_pose_ttt.py','prepare','--rank',str(i),'--workers','8']) for i in range(8)])
        command('index');status('exporting_actual_input_audit');command('contacts')
        export=json.loads((OUT/'visual_audit/export.json').read_text())
        review=OUT/'visual_audit/review.json'
        status('waiting_actual_input_image_review',sheets=len(export['sheets']),review_path=str(review))
        while not review.exists():time.sleep(10)
        rev=json.loads(review.read_text());assert rev['approved'] and rev['actual_image_inspection'] and rev['sheets']==export['sheets']
        assert rev['plan_sha256']==sha256_file(OUT/'plan.json') and rev['index_sha256']==sha256_file(OUT/'episode_index.json')
        assert all(sha256_file(Path(s['path']))==s['sha256'] for s in rev['sheets'])
        status('checking_real_input_invariants');execute([('invariants',['scripts/occluded_pose_ttt.py','invariants'])])
        status('P1_training_256_effective_updates')
        names=['similarity_historical','full2d_historical','similarity_varied','full2d_varied','static_historical','static_varied']
        tasks=[(f'train_{n}_{seed}',['scripts/occluded_pose_ttt.py','train','--name',n,'--seed',str(seed),'--presentations','256']) for n in names for seed in (11,29,47)]
        execute(tasks)
        for n in names:
            for seed in (11,29,47):
                f=OUT/'training'/f'{n}_seed{seed}_n256'/'receipt.json';rec=json.loads(f.read_text());assert rec['complete'] and rec['optimizer_updates']==256
        status('preparing_fixed_basis_controls')
        execute([('fixed_controls',['scripts/run_pose_formal_experiments.py','fixed'])])
        checkpoints=sorted((OUT/'training').glob('*/final.pt'))
        status('P1_label_free_paired_inference',checkpoints=len(checkpoints))
        execute([(f'infer_{c.parent.name}_{i}',['scripts/occluded_pose_ttt.py','infer','--checkpoint',str(c),'--rank',str(i),'--workers','8']) for c in checkpoints for i in range(8)])
        status('P1_independent_full_mesh_evaluation')
        execute([(f'evaluate_{c.parent.name}',['scripts/occluded_pose_ttt.py','evaluate','--checkpoint',str(c)]) for c in checkpoints])
        from motionttt.pose_recovery.statistics import summarize
        promoted=summarize()
        status('P1_metrics_ready_output_visual_review_pending',promoted=promoted,training_prediction_metrics_complete=True,actual_output_visual_review_complete=False,formal_paper_acceptance_complete=False)

if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.exit(1)
