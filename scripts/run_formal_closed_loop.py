"""Authorized formal research training after explicit dataset readiness.

An unreviewed dataset never passes this gate. Test data is used only after the
final model is fixed; all inference controls share the same pixel-derived bank.
"""
from pathlib import Path
import argparse,json,os,subprocess,time,fcntl,sys,hashlib
import signal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motionttt.runtime import sha256_file
ROOT=Path(__file__).resolve().parents[1];DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1');OUT=ROOT/'assets/runs/formal_recovery_v1';PYTHON=str(ROOT/'assets/environments/pilot/bin/python')
def js(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def free(gpus):
 status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True);mem={r.split(',')[0].strip():int(r.split(',')[1]) for r in status.splitlines()};return all(mem[g]<512 for g in gpus)
def stage(name,commands):
 stamp=OUT/'stages'/(name+'.json')
 if stamp.exists() and json.loads(stamp.read_text()).get('success'):return
 state={'stage':name,'running':True,'started_at':time.time()};js(OUT/'status.json',state);ps=[];files=[]
 try:
  for rank,(cmd,env) in enumerate(commands):
   log=OUT/'logs'/(name+f'_{rank}.log');log.parent.mkdir(parents=True,exist_ok=True);f=log.open('a');files.append(f);ps.append(subprocess.Popen([PYTHON]+cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT))
  state['pids']=[p.pid for p in ps];js(OUT/'status.json',state)
  while any(p.poll() is None for p in ps):
   if any(p.poll() not in (None,0) for p in ps):
    for sibling in ps:
     if sibling.poll() is None:sibling.terminate()
    for sibling in ps:
     try:sibling.wait(timeout=30)
     except subprocess.TimeoutExpired:sibling.kill();sibling.wait()
    break
   time.sleep(10)
  state.update(running=False,exit_codes=[p.returncode for p in ps],finished_at=time.time(),success=all(p.returncode==0 for p in ps));js(stamp,state);js(OUT/'status.json',state)
  if not state['success']:raise RuntimeError('Closed loop stage failed: '+name)
 finally:
  for f in files:f.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--gpus',default='0,1,2,3,4,5,6,7');p.add_argument('--warmup-steps',type=int,default=2000);p.add_argument('--meta-steps',type=int,default=2000);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  report=DATA/'manifests/readiness.json'
  if report.exists():
   ready=json.loads(report.read_text())
   if ready.get('training_ready') is True and ready.get('file_integrity_passed') is True and ready.get('source_disjoint_verified') is True and ready.get('manual_visual_acceptance_completed') is True:break
  js(OUT/'status.json',{'stage':'waiting_for_reviewed_dataset','running':True,'training_started':False});time.sleep(30)
 if a.warmup_steps<1 or a.meta_steps<1:raise ValueError('Training schedule must be positive')
 manifest=DATA/'manifests/clips.jsonl';rows=[json.loads(x) for x in manifest.read_text().splitlines()];first=next(r for r in rows if r['split']=='train');front=first['frontend_config'];gpus=a.gpus.split(',');world=len(gpus)
 base=json.loads((ROOT/'configs/experiments/local_recovery_v2.json').read_text());base.update(seed=20261004);base['training'].update(checkpoint_every=250,inner_steps=3,inner_lr=1.0,gradient_accumulation=1);base['extractor']['config']=front;base['tracking'].update(mode='online',project='MotionTTT',entity='zihao-wu')
 warm=json.loads(json.dumps(base));warm['training']['learning_rate']=1e-4;meta=json.loads(json.dumps(base));meta['training']['learning_rate']=3e-5
 warm_config=OUT/'configs/warmup.json';meta_config=OUT/'configs/meta.json';js(warm_config,warm);js(meta_config,meta)
 intent={'manifest_sha256':sha256_file(manifest),'warmup_steps':a.warmup_steps,'meta_steps':a.meta_steps,'gpus':gpus,'warmup_config_sha256':sha256_file(warm_config),'meta_config_sha256':sha256_file(meta_config),'test_checkpoint_selection':'predeclared final step','inner_steps':3,'test_steps':3}
 intent_path=OUT/'intent.json'
 if intent_path.exists() and json.loads(intent_path.read_text())!=intent:raise ValueError('Immutable formal run intent changed; create a new run version')
 js(intent_path,intent)
 env=dict(os.environ,HTTP_PROXY='http://127.0.0.1:15732',HTTPS_PROXY='http://127.0.0.1:15732',NO_PROXY='localhost,127.0.0.1',http_proxy='http://127.0.0.1:15732',https_proxy='http://127.0.0.1:15732',no_proxy='localhost,127.0.0.1')
 def wait_free():
  while not free(gpus):time.sleep(30)
 def workers(script,args):return [([script]+args+['--rank',str(i),'--workers',str(world)],dict(env,CUDA_VISIBLE_DEVICES=g,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')) for i,g in enumerate(gpus)]
 wait_free();stage('banks',workers('scripts/prepare_recovery_bank.py',['--config',str(meta_config)]));stage('bank_index',[(['scripts/prepare_recovery_bank.py','--config',str(meta_config),'--index-only'],env)])
 bank=ROOT/'assets/preparation/formal_recovery_v1/episode_bank.json'
 for kind,steps,config in [('warmup',a.warmup_steps,warm_config),('meta',a.meta_steps,meta_config)]:
  wait_free();out=OUT/('warmup8' if kind=='warmup' else 'meta8_geometry_v2');jobs=[]
  for rank,g in enumerate(gpus):
   worker=dict(env,CUDA_VISIBLE_DEVICES=g,RANK=str(rank),WORLD_SIZE=str(world),LOCAL_RANK='0',MASTER_ADDR='127.0.0.1',MASTER_PORT='29841',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
   cmd=['scripts/train_recovery_module.py','--stage',kind,'--config',str(config),'--manifest',str(manifest),'--bank-index',str(bank),'--steps',str(steps),'--output-dir',str(out),'--run-scope','project_research_formal_v1','--shuffle-episodes']
   if (out/'checkpoint.pt').exists():cmd+=['--resume',str(out/'checkpoint.pt')]
   elif kind=='meta':cmd+=['--initialize-from',str(OUT/'warmup8/checkpoint.pt')]
   jobs.append((cmd,worker))
  stage(kind,jobs)
 # Final-step checkpoint is fixed in advance, no test-label checkpoint selection.
 for split in ['validation','test']:
  wait_free();stage('evaluate_'+split,workers('scripts/evaluate_recovery.py',['--config',str(meta_config),'--checkpoint',str(OUT/'meta8_geometry_v2/checkpoint.pt'),'--warmup',str(OUT/'warmup8/checkpoint.pt'),'--split',split]))
 stage('paired_summary',[(['scripts/summarize_recovery.py','--run-root',str(OUT),'--meta-checkpoint',str(OUT/'meta8_geometry_v2/checkpoint.pt'),'--wandb'],env)])
 stage('visual_exports',[(['scripts/visualize_recovery.py'],env)])
 js(OUT/'status.json',{'stage':'metrics_complete_pending_visual_review','running':False,'training_started':True,'training_complete':True,'formal_benchmark':False,'method_benefit_claimed':False})
if __name__=='__main__':
 try:main()
 except Exception as e:js(OUT/'status.json',{'stage':'failed','running':False,'error_type':type(e).__name__,'reason':str(e)});raise
