"""Finite read-only GPU telemetry for a specific executor process."""
import argparse,fcntl,json,subprocess,time,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--executor-pid',type=int,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True)
with (a.directory/'resource_monitor.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=time.time();rows=0
 with (a.directory/'gpu_telemetry.jsonl').open('a',buffering=1) as output:
  while Path(f'/proc/{a.executor_pid}').exists():
   result=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
   try:
    phase=json.loads((a.directory/'execution_status.json').read_text()).get('stage')
   except (FileNotFoundError,json.JSONDecodeError):phase=None
   rec={'time_unix':time.time(),'phase':phase,'nvidia_smi_exit_code':result.returncode,'gpu':[]}
   if result.returncode==0:
    for line in result.stdout.splitlines():
     i,u,m,w=[v.strip() for v in line.split(',')];rec['gpu'].append({'index':int(i),'utilization_percent':float(u),'memory_used_mib':float(m),'power_watts':float(w)})
   output.write(json.dumps(rec,allow_nan=False)+'\n');rows+=1;time.sleep(10)
 (a.directory/'resource_monitor_complete.json').write_text(json.dumps({'complete':True,'pid':os.getpid(),'executor_pid':a.executor_pid,'samples_this_invocation':rows,'started_unix':start,'finished_unix':time.time()})+'\n')
