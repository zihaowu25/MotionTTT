"""Finite, one-process-per-GPU renderer for sealed qualitative case plans."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--gpu-uuids',nargs='+',required=True)
    ap.add_argument('--render-script',choices=['render_motion_comparison.py','render_motion_reference.py','render_motion_gt_multiview.py'],default='render_motion_comparison.py')
    a=ap.parse_args();plan_path=Path(a.plan).resolve();plan=read(plan_path);run=plan_path.parent
    assert len(a.gpu_uuids)==len(set(a.gpu_uuids))
    gpuinfo=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    known={line.split(',')[1].strip():(int(line.split(',')[0]),int(line.split(',')[2])) for line in gpuinfo.splitlines()}
    for uuid in a.gpu_uuids:
        assert uuid in known and known[uuid][0] in [0,1,2,3] and known[uuid][1]<512,(uuid,known.get(uuid))
    status={'schema':'finite_qualitative_renderer_v1','plan_sha256':sha(plan_path),'pid':os.getpid(),'gpu_uuids':a.gpu_uuids,'complete':False,'render_script':a.render_script,'render_script_sha256':sha(ROOT/'scripts'/a.render_script),'cases':{}}
    sp=run/'execution_status.json';lock=threading.Lock();jobs=queue.Queue()
    for case in plan['cases']:jobs.put(case)
    logs=run/'logs';logs.mkdir(exist_ok=True)
    def worker(uuid):
        while True:
            try:case=jobs.get_nowait()
            except queue.Empty:return
            identity=case['backbone']+'/'+case['case'];log=logs/(identity.replace('/','__')+'.log')
            assert sha(case['spec'])==case['spec_sha256']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
            command=[sys.executable,str(ROOT/'scripts'/a.render_script),'--spec',case['spec'],'--output',case['output'],'--renderer','cuda']
            with log.open('ab') as output:
                proc=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
                with lock:
                    status['cases'][identity]={'status':'running','pid':proc.pid,'GPU_UUID':uuid,'log':str(log),'output':case['output']};write(sp,status)
                code=proc.wait()
            with lock:
                status['cases'][identity]['exit_code']=code
                status['cases'][identity]['status']='complete' if code==0 else 'failed'
                status['cases'][identity]['ended_UTC']=datetime.now(timezone.utc).isoformat();write(sp,status)
            jobs.task_done()
    write(sp,status)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpu_uuids)) as pool:
        results=[pool.submit(worker,uuid) for uuid in a.gpu_uuids]
        for future in results:future.result()
    status['complete']=len(status['cases'])==len(plan['cases']) and all(r['status']=='complete' for r in status['cases'].values())
    write(sp,status)
    if not status['complete']:raise SystemExit(1)
    print(json.dumps({'complete':True,'cases':len(status['cases'])}),flush=True)
if __name__=='__main__':main()
