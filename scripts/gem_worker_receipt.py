"""Small finite process wrapper: durable child exit code, no GPU imports."""
import json,os,subprocess,sys,time
from pathlib import Path

receipt=Path(sys.argv[1]);receipt.parent.mkdir(parents=True,exist_ok=True)
start=time.time();command=sys.argv[2:]
process=subprocess.Popen(command)
result=process.wait()
tmp=receipt.with_suffix('.partial')
tmp.write_text(json.dumps(dict(command=command,pid=process.pid,exit_code=result,
    started_at=start,finished_at=time.time(),complete=result==0))+ '\n')
os.replace(tmp,receipt)
sys.exit(result)
