"""Finite prospective evaluation, waiting for actual reviews and fixed training."""
from pathlib import Path
import sys,json,time,fcntl,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_paper_sealed_bank as sealed
sealed.configure()
import run_paper_closed_loop as driver
driver.OUT=sealed.OUT
from motionttt.runtime import sha256_file
from prepare_paper_ttt import write,gate

def run(p):
 plan=gate();p.status('preparing_sealed_inputs',sources=plan['sources'],requested_conditions=len(plan['jobs']))
 while len(list((sealed.OUT/'inputs').glob('*/receipt.json')))<len(plan['jobs']):
  pids=[int(f.read_text()) for f in sealed.OUT.glob('prepare_*.pid')];active=[pid for pid in pids if Path(f'/proc/{pid}').exists()]
  p.status('preparing_sealed_inputs',requested_conditions=len(plan['jobs']),completed_conditions=len(list((sealed.OUT/'inputs').glob('*/receipt.json'))),active_preparation_pids=active)
  if not active:raise RuntimeError('Sealed preparation stopped before all receipts')
  time.sleep(30)
 p.command('index_sealed',['scripts/prepare_paper_sealed_bank.py','index'])
 p.wait([p.launch(f'verify_sealed_{rank}',['scripts/prepare_paper_sealed_bank.py','worker','--rank',str(rank),'--workers','2'],rank) for rank in range(2)])
 p.command('sealed_full_body_GT',['scripts/prepare_paper_body_labels.py','--dataset','sealed','--rank','0','--workers','1'],0)
 # Extend the still-running main preparation on these now-free GPUs. No
 # recurring task is created; each tail worker exits after its finite queue.
 parent_plan=json.loads((sealed.PARENT/'preparation_plan.json').read_text());write(sealed.PARENT/'boost_assignments.json',{'job_ids':[j['id'] for j in reversed(parent_plan['jobs']) if not(sealed.PARENT/'inputs'/j['id']/'receipt.json').exists()],'preparation_plan_sha256':sha256_file(sealed.PARENT/'preparation_plan.json'),'purpose':'finite two-GPU queue extension; job seeds and physical input semantics unchanged'})
 for rank in range(2):
  job=p.launch(f'boost_main_{rank}',['scripts/run_paper_preparation_boost.py','--rank',str(rank)],rank)
  (sealed.PARENT/'logs'/f'prepare_boost_{rank}.pid').write_text(str(job[1].pid))
  p.boost_jobs=getattr(p,'boost_jobs',[])+[job]
 p.command('export_sealed_inputs',['scripts/prepare_paper_sealed_bank.py','review']);p.review_gate(sealed.OUT/'visual_audit');p.wait(p.boost_jobs)
 p.status('waiting_fixed_last_checkpoints_and_development_execution')
 while not(sealed.PARENT/'execution_checkpoint.json').exists():
  state=sealed.PARENT/'status.json'
  if state.exists() and json.loads(state.read_text()).get('stage')=='failed':raise RuntimeError('Parent training/development execution failed; preserve this sealed set')
  time.sleep(30)
 parent=json.loads((sealed.PARENT/'execution_checkpoint.json').read_text());assert parent['development_training_prediction_metrics_complete']
 for mode in ('M1','B1'):
  for seed in (11,29,47):
   d=sealed.PARENT/'training'/f'{mode}_seed_{seed}';r=json.loads((d/'training.json').read_text());assert r['complete'] and r['steps']==1024 and sha256_file(d/'step_1024.pt')==r['final_checkpoint_sha256']
 for stage in ('predict','controls','body'):
  p.status('sealed_'+stage);p.wait([p.launch(f'sealed_{stage}_{rank}',['scripts/prepare_paper_sealed_bank.py',stage,'--rank',str(rank),'--workers','8'],rank) for rank in range(8)])
 for stage in ('evaluate','full_metrics','render'):p.status('sealed_'+stage);p.command('sealed_'+stage,['scripts/prepare_paper_sealed_bank.py',stage,'--workers','8'])
 p.status('sealed_metrics_ready_actual_output_visual_review_pending',actual_sources=plan['sources'],target50_met=plan['target50_met'],real_dataset_evaluation_complete=False)
 write(sealed.OUT/'execution_checkpoint.json',{'source_commit':p.commit,'source_files':p.source,'exit_codes':p.exits,'sealed_prediction_metrics_complete':True,'actual_output_visual_review_complete':False,'formal_paper_acceptance_complete':False,'actual_sources':plan['sources']})
if __name__=='__main__':
 with(sealed.OUT/'pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p=driver.Pipeline();write(sealed.OUT/'execution_source.json',{'source_commit':p.commit,'source_files':p.source,'start_unix':p.started})
  try:run(p)
  except BaseException as exc:p.status('failed',error=str(exc),traceback=traceback.format_exc());raise
