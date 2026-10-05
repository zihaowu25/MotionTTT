"""One authorized execution, with explicit human-image review gates.

This is a finite training pipeline, not a scheduler or recurring automation.
It never fabricates visual approval and records actual subprocess exit codes.
"""
from pathlib import Path
import sys,json,time,subprocess,os,fcntl,hashlib,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write,gate
from motionttt.runtime import sha256_file
PYTHON=str(ROOT/'assets/environments/pilot/bin/python')

class Pipeline:
 def __init__(self):
  self.logs=OUT/'logs';self.logs.mkdir(exist_ok=True);self.started=time.time();self.exits={}
  self.source={str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'motionttt').rglob('*.py'))+sorted((ROOT/'scripts').glob('*.py'))}
  self.commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 def check(self):
  assert all(sha256_file(ROOT/k)==v for k,v in self.source.items()),'Source changed during execution; migrate with a recorded version'
 def status(self,stage,**fields):
  write(OUT/'status.json',{'stage':stage,'elapsed_seconds':time.time()-self.started,'complete':False,'source_commit':self.commit,'exits':self.exits,**fields})
 def launch(self,name,args,gpu=None):
  self.check();env=dict(os.environ,OMP_NUM_THREADS='2')
  if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
  log=(self.logs/(name+'.log')).open('a');child=subprocess.Popen([PYTHON,'-u',*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  write(self.logs/(name+'.process.json'),{'pid':child.pid,'args':args,'gpu':gpu,'started_unix':time.time(),'exit_code':None});return name,child,log
 def wait(self,jobs):
  pending=list(jobs)
  while pending:
   done=[]
   for name,child,log in pending:
    code=child.poll()
    if code is not None:
     log.close();self.exits[name]=code;p=self.logs/(name+'.process.json');r=json.loads(p.read_text());r.update(exit_code=code,finished_unix=time.time());write(p,r);done.append((name,child,log))
     if code!=0:
      self.status('failed',failed_job=name,exit_code=code);raise RuntimeError(f'{name} exited {code}; inspect {name}.log')
   pending=[p for p in pending if p not in done]
   if pending:time.sleep(10)
  self.check()
 def command(self,name,args,gpu=None):self.wait([self.launch(name,args,gpu)])
 def review_gate(self,folder):
  export=json.loads((folder/'export.json').read_text());review=folder/'review.json'
  while not review.exists():
   self.status('waiting_actual_input_image_review',review_path=str(review),sheet_count=len(export['sheets']));time.sleep(30)
  r=json.loads(review.read_text());assert r['approved'] and r['actual_image_inspection'];assert r['plan_sha256']==sha256_file(OUT/'preparation_plan.json') and r['index_sha256']==sha256_file(OUT/'episode_index.json');assert r['sheets']==export['sheets'];assert all(sha256_file(x['path'])==x['sha256'] for x in r['sheets'])
 def main(self):
  p=gate();self.status('preparing_new_inputs',requested_conditions=len(p['jobs']))
  # Adopt already-started, deduplicated preparation workers without launching
  # another computation for the same condition. Re-run idempotently afterwards
  # so the verification stage has captured real exit codes.
  while len(list((OUT/'inputs').glob('*/receipt.json')))<len(p['jobs']):
   active=[]
   for pidfile in self.logs.glob('prepare_*.pid'):
    pid=int(pidfile.read_text())
    if Path(f'/proc/{pid}').exists():active.append(pid)
   completed=len(list((OUT/'inputs').glob('*/receipt.json')));self.status('preparing_new_inputs',requested_conditions=len(p['jobs']),completed_conditions=completed,active_preparation_pids=active)
   if not active:raise RuntimeError('Preparation stopped before all requested receipts')
   time.sleep(30)
  self.command('index_inputs',['scripts/prepare_paper_ttt.py','index'])
  status=json.loads((OUT/'preparation_status.json').read_text())
  assert all(r.get('declared_missing_evidence') is True for r in status['input_failures']),'Unexpected input failures must be repaired'
  self.status('retained_unavailable_inputs',unavailable_conditions=len(status['input_failures']),policy='No fabricated output; train presentation without update; all paired metrics NA')
  # The original work is complete; these verifiers skip every saved condition.
  self.wait([self.launch(f'verify_prepare_{rank}',['scripts/prepare_paper_ttt.py','worker','--rank',str(rank),'--workers','6'],gpu=rank+2) for rank in range(6)])
  self.command('export_input_review',['scripts/review_paper_ttt.py'])
  self.review_gate(OUT/'visual_audit')
  self.status('training_B1_M1')
  self.wait([self.launch(f'audit_inputs_{rank}',['scripts/audit_paper_inputs.py','--rank',str(rank),'--workers','4']) for rank in range(4)])
  meta=[];static=[]
  for gpu,(method,seed) in zip(range(2,8),[(m,s) for m in ('M1','B1') for s in (11,29,47)]):
   job=self.launch(f'train_{method}_{seed}',['scripts/train_paper_ttt.py',method,'--seed',str(seed)],gpu)
   (meta if method=='M1' else static).append(job)
  controls=self.launch('calibrate_controls',['scripts/calibrate_paper_controls.py'],0)
  body_GT=self.launch('prepare_full_body_GT',['scripts/prepare_paper_body_labels.py','--rank','0','--workers','1'],1)
  self.wait(static)
  self.status('meta_training_and_development_mechanism')
  self.command('calibrate_diagnostic_gradients',['scripts/diagnose_paper_ttt.py','calibrate'],5)
  diagnostics=[self.launch(f'diagnose_{rank}',['scripts/diagnose_paper_ttt.py','diagnose','--rank',str(rank),'--workers','3'],rank+5) for rank in range(3)]
  self.wait([*meta,controls,body_GT,*diagnostics])
  self.command('summarize_mechanism',['scripts/summarize_paper_diagnostics.py'])
  for m in ('M1','B1'):
   for s in (11,29,47):
    r=json.loads((OUT/'training'/f'{m}_seed_{s}'/'training.json').read_text());assert r['complete'] and r['steps']==1024 and r['frozen_backbone_unchanged']
  self.status('waiting_free_gpus_for_development_prediction')
  while True:
   processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
   if not processes:break
   time.sleep(30)
  self.status('development_label_free_prediction')
  self.wait([self.launch(f'predict_{rank}',['scripts/predict_paper_ttt.py','--rank',str(rank),'--workers','8'],rank) for rank in range(8)])
  self.status('development_strong_controls')
  self.wait([self.launch(f'controls_{rank}',['scripts/predict_paper_controls.py','--rank',str(rank),'--workers','8'],rank) for rank in range(8)])
  self.status('development_full_body_conversion')
  self.wait([self.launch(f'body_{rank}',['scripts/export_paper_ttt_body.py','--rank',str(rank),'--workers','8'],rank) for rank in range(8)])
  self.status('independent_development_metrics');self.command('development_metrics',['scripts/evaluate_paper_ttt.py'])
  self.command('development_full_body_metrics',['scripts/evaluate_paper_body.py'])
  self.status('rendering_development_results')
  self.command('render_development',['scripts/render_paper_ttt.py','--workers','8'])
  self.status('development_metrics_ready_visual_review_pending',formal_sealed_evaluation_complete=False,real_dataset_evaluation_complete=False)
  write(OUT/'execution_checkpoint.json',{'source_commit':self.commit,'source_files':self.source,'exit_codes':self.exits,'development_training_prediction_metrics_complete':True,'actual_output_visual_review_complete':False,'formal_paper_acceptance_complete':False})

if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p=Pipeline();write(OUT/'execution_source.json',{'source_commit':p.commit,'source_files':p.source,'start_unix':p.started})
  try:p.main()
  except BaseException as exc:p.status('failed',error=str(exc),traceback=traceback.format_exc());raise
