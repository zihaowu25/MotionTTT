"""Finite GEM experiment coordinator. Human image gates are never auto-approved."""
import collections,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/runs/gem_ttt_v1'


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');tmp.replace(path)
def state(stage,**kwargs):
    write(OUT/'execution_status.json',dict(stage=stage,time_unix=time.time(),coordinator_pid=os.getpid(),**kwargs))
    print(stage,kwargs,flush=True)


def alive(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def launch(name,gpu,command):
    receipt=OUT/'processes'/f'{name}.json';launchfile=receipt.with_suffix('.launch.json')
    if receipt.exists():
        if read(receipt)['exit_code']!=0:raise RuntimeError(f'{name} failed; inspect log and explicitly migrate/retry')
        return receipt
    if launchfile.exists():
        previous=read(launchfile)
        if previous['command']!=command:raise ValueError(f'{name} resume command differs')
        if alive(previous['pid']):return receipt
        raise RuntimeError(f'{name} died without a durable exit receipt')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    log=(OUT/f'{name}.log').open('w')
    process=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/gem_worker_receipt.py'),str(receipt),*command],
        cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(launchfile,dict(pid=process.pid,gpu=gpu,command=command,coordinator_sha256=sha(__file__)))
    return receipt


def wait_all(receipts,stage):
    while True:
        finished=[p for p in receipts if p.exists()]
        errors=[str(p) for p in finished if read(p)['exit_code']!=0]
        if errors:raise RuntimeError(f'{stage} failed: {errors}')
        if len(finished)==len(receipts):return
        time.sleep(20)


def pool(tasks,gpus,stage):
    queue=list(tasks);running={}
    while queue or running:
        for gpu in gpus:
            if gpu not in running and queue:
                name,command=queue.pop(0);running[gpu]=(name,launch(name,gpu,command))
        for gpu,(name,path) in list(running.items()):
            if path.exists():
                if read(path)['exit_code']!=0:raise RuntimeError(f'{name} failed')
                del running[gpu]
        if queue or running:time.sleep(20)


def python_code(code):return [sys.executable,'-u','-c',code]
def cli(*args):return [sys.executable,'-u',str(ROOT/'scripts/gem_ttt.py'),*map(str,args)]
def distributed_code(code):
    # torchrun owns only this two-GPU process group; it does not join KML jobs.
    return [sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
            '--run-path',str(ROOT/'scripts/gem_distributed_entry.py'),code]


def inference_task(model,steps=3):
    # Predictions are sealed before the independent label module is imported.
    code=f'from motionttt.experiments.gem.inference import infer;infer({model!r},{steps});from motionttt.experiments.gem.evaluation import evaluate;evaluate({model!r},{steps})'
    return f'infer_evaluate_{model}_k{steps}',python_code(code)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'coordinator.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state('preparing_8_gpus',target=len(read(OUT/'plan.json')['jobs']))
    receipts=[OUT/'processes'/f'prepare_{i}.json' for i in range(8)]
    wait_all(receipts,'preparation')
    expected={r['job']['id'] for r in read(OUT/'plan.json')['jobs']}
    inputs=list((OUT/'inputs').glob('*/receipt.json'))
    if {p.parent.name for p in inputs}!=expected:raise ValueError('Preparation coverage incomplete')
    state('calibrating_train_only',input_status=dict(collections.Counter(read(p)['status'] for p in inputs)))
    pool([(f'calibrate_{i}',cli('calibrate','--rank',i,'--workers',8)) for i in range(8)],list(range(8)),'calibration')
    wait_all([launch('finalize_calibration',0,python_code('from motionttt.experiments.gem.calibration import finalize;finalize()'))],'calibration_finalize')
    state('final_engineering_checks')
    external_check=launch('final_external_episode',7,[sys.executable,'-u',str(ROOT/'scripts/verify_gem_external_episode.py')])
    wait_all([launch('final_e0',0,cli('debug'))],'E0')
    wait_all([launch('final_exact_meta',0,python_code('from motionttt.experiments.gem.meta_debug import run;run()'))],'exact_meta')
    precision=read(OUT/'protocol/training_precision.json')['chosen']
    wait_all([launch('final_precision',0,python_code(f'from motionttt.experiments.gem.precision_debug import run;run({precision!r})'))],'precision_check')
    if read(OUT/'protocol/online.json')['meta_precision']!=read(OUT/'protocol/training_precision.json')['chosen']:
        raise ValueError('Offline precision choice changed after calibration; re-seal explicitly')
    wait_all([launch('final_meta_math',0,python_code('from motionttt.experiments.gem.meta_math_debug import run;run()'))],'three_step_math')
    wait_all([launch('final_distributed_meta','0,1',distributed_code('check'))],'support_parallel_meta')
    wait_all([launch('debug_train_once','0,1',distributed_code('train_debug:997:1'))],'debug_train_step')
    checkpoint=OUT/'debug/training/seed997/final.pt'
    before=read(checkpoint.with_suffix('.complete.json'))
    wait_all([launch('debug_train_resume','0,1',distributed_code('train_debug:997:1'))],'debug_resume')
    after=read(checkpoint.with_suffix('.complete.json'))
    if (before['effective_updates']!=1 or after['effective_updates']!=1 or before['cursor']!=after['cursor'] or
        before['basis_sha256']!=after['basis_sha256']):
        raise ValueError('Resume repeated an already completed update')
    wait_all([launch('debug_reject_resume','0,1',distributed_code('reject_resume_mismatch'))],'debug_resume_rejection')
    write(OUT/'debug/resume_acceptance.json',dict(passed=True,before=before,after=after,
        mismatched_configuration_rejected=read(OUT/'debug/resume_mismatch_acceptance.json')['passed']))
    code="""from motionttt.experiments.gem.inference import infer,forbid_labels
from motionttt.experiments.gem.runtime import OUT,rows,write
import json
try:
 with forbid_labels(): (OUT/'offline_labels.json').read_text()
except PermissionError: pass
else: raise AssertionError('Label guard did not reject the label index')
candidate=next(r['job']['id'] for r in rows('development') if json.loads((OUT/'inputs'/r['job']['id']/'receipt.json').read_text())['status']=='ready')
infer('fixed',3,ident=candidate,debug=True)
write(OUT/'debug/label_guard_acceptance.json',dict(passed=True,id=candidate,actual_inference_labels_prohibited=True))
"""
    wait_all([launch('final_online_guard',0,python_code(code))],'label_guard')
    wait_all([external_check],'actual_external_episode')
    wait_all([launch('input_media',0,cli('visualize','--model','input'))],'input_audit_media')
    state('awaiting_actual_input_image_review',manifest=str(OUT/'input_audit/manifest.json'))
    while not (OUT/'input_audit/review.json').exists():time.sleep(20)
    wait_all([launch('seal',0,cli('seal'))],'source_seal')
    state('training_and_paired_inference',training_seeds=[11,29,47],effective_updates=1024)
    training=[launch(f'train_seed{seed}',f'{2*i},{2*i+1}',distributed_code(f'train:{seed}:1024')) for i,seed in enumerate([11,29,47])]
    tasks=[inference_task(m,k) for m,k in [('g0',0),('fixed',3),('direct',3),('q100',0),('q200',0),('fixed',1),('fixed',5)]]
    pool(tasks,[6,7],'fixed_and_sampling_controls')
    state('preparing_external_emdb_2_gpus',meta_training_continues=True)
    wait_all([launch('external_plan',6,python_code('from motionttt.experiments.gem.external import make_plan;make_plan()'))],'external_plan')
    pool([(f'external_prepare_{i}',python_code(f'from motionttt.experiments.gem.external import prepare;prepare({i},2)'))
          for i in range(2)],[6,7],'external_preparation')
    wait_all([launch('external_long_native_identity',6,[sys.executable,'-u',str(ROOT/'scripts/verify_gem_external_long_identity.py')])],'whole_video_identity')
    wait_all([launch('external_input_media',6,python_code('from motionttt.experiments.gem.external_visual import input_audit;input_audit()'))],'external_input_media')
    state('awaiting_actual_external_input_image_review',meta_training_continues=True,
          manifest=str(OUT/'external_emdb/input_audit/manifest.json'))
    while not (OUT/'external_emdb/input_audit/review.json').exists():time.sleep(20)
    external_tasks=[]
    for model in ['g0','fixed']:
        code=f'from motionttt.experiments.gem.external import infer;infer({model!r});from motionttt.experiments.gem.external_evaluation import evaluate;evaluate({model!r})'
        external_tasks.append(('external_infer_evaluate_'+model,python_code(code)))
    pool(external_tasks,[6,7],'external_fixed_inference')
    state('waiting_for_final_meta_checkpoints')
    wait_all(training,'meta_training')
    tasks=[inference_task(f'meta{s}',3) for s in [11,29,47]]
    tasks += [inference_task(f'zero{s}',0) for s in [11,29,47]]
    tasks += [inference_task('meta11',k) for k in [1,5]]+[inference_task('other_meta11',3)]
    state('meta_paired_inference_and_evaluation')
    pool(tasks,list(range(8)),'meta_inference')
    state('native_ik_paired_readout')
    pp=[]
    for name in ['g0','fixed_k3','q100','q200','meta11_k3','meta29_k3','meta47_k3']:
        code=f'from motionttt.experiments.gem.postprocessing import run;run({name!r});from motionttt.experiments.gem.evaluation import evaluate;evaluate({(name+"_pp")!r},0)'
        pp.append(('native_ik_'+name,python_code(code)))
    pool(pp,list(range(8)),'native_ik')
    state('external_meta_paired_inference')
    external_tasks=[]
    for seed in [11,29,47]:
        for rank in range(2):
            model=f'meta{seed}'
            code=f'from motionttt.experiments.gem.external import infer;infer({model!r},{rank},2);from motionttt.experiments.gem.external_evaluation import evaluate;evaluate({model!r},{rank},2)'
            external_tasks.append((f'external_meta{seed}_{rank}',python_code(code)))
    pool(external_tasks,list(range(8)),'external_meta_inference')
    wait_all([launch('external_summarize',0,python_code('from motionttt.experiments.gem.external_evaluation import summarize;summarize()'))],'external_summary')
    wait_all([launch('summarize',0,cli('summarize'))],'summary')
    state('exporting_paired_visual_media')
    pool([(f'visual_{i}',cli('visualize','--model','results','--rank',i,'--workers',8)) for i in range(8)],list(range(8)),'visualization')
    pool([(f'external_visual_{i}',python_code(f'from motionttt.experiments.gem.external_visual import result_media;result_media({i},8)'))
          for i in range(8)],list(range(8)),'external_visualization')
    state('awaiting_actual_result_image_review',directory=str(OUT/'visual_acceptance'))
    while not (OUT/'visual_acceptance/review.json').exists():time.sleep(20)
    review=read(OUT/'visual_acceptance/review.json')
    if not review['approved']:raise ValueError('Output images are not accepted')
    for path,expected_sha in review['media'].items():
        if sha(path)!=expected_sha:raise ValueError('Reviewed media changed')
    state('awaiting_actual_external_result_image_review',directory=str(OUT/'external_emdb/visual_acceptance'))
    while not (OUT/'external_emdb/visual_acceptance/review.json').exists():time.sleep(20)
    review=read(OUT/'external_emdb/visual_acceptance/review.json')
    if not review['approved']:raise ValueError('External output image review missing')
    for path,expected_sha in review['media'].items():
        if sha(path)!=expected_sha:raise ValueError('External reviewed media changed')
    state('all_numerical_and_visual_complete',summary_sha256=sha(OUT/'summary.json'),
          result_review_sha256=sha(OUT/'visual_acceptance/review.json'),external_emdb_complete=True,
          external_summary_sha256=sha(OUT/'external_emdb/summary.json'),
          external_review_sha256=sha(OUT/'external_emdb/visual_acceptance/review.json'))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('needs_debug',error=f'{type(exc).__name__}: {exc}')
        raise
