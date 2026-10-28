"""Finite read-only health monitor for one explicitly bounded paper evaluation."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from ttt_horizon_panel import read,write
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"

def tail_event(path):
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-16000));lines=f.read().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (ValueError,TypeError):continue
    return {}

def safe(path):
    try:return read(path)
    except (OSError,ValueError):return {}

def main():
    dest=OUT/"execution/health_monitor";dest.mkdir(parents=True,exist_ok=True)
    with (dest/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipts={};previous=None;iteration=0
        while not (OUT/"acceptance_complete.json").exists():
            for p in (OUT/"predictions").glob("*/*/*/online_receipt.json"):
                if str(p) not in receipts:
                    r=safe(p)
                    if r.get("complete"):receipts[str(p)]=r
            scores=safe(OUT/"evaluation/status.json");controls=safe(OUT/"controls/status.json")
            train={}
            for p in (OUT/"controls").glob("**/training/*/events.jsonl"):
                e=tail_event(p);train[str(p.parent.relative_to(OUT))]={k:e.get(k) for k in ["updates","cursor","seconds","loss_m","gradient_norm"]}
            executions={str(p.parent.relative_to(OUT/"execution")):safe(p) for p in (OUT/"execution").glob("*/status.json") if p.parent.name!="health_monitor"}
            failures=[dict(path=str(p),error=safe(p).get("error")) for p in (OUT/"worker_errors").glob("*.json")]
            code=subprocess.run(["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
            gpu=[line.strip() for line in code.stdout.splitlines()]
            value=dict(schema="paper_evaluation_health_v1",complete=False,stage="running_measured_evaluation",
                       updated=time.time(),finite_process=True,no_scheduled_task=True,monitor_pid=os.getpid(),
                       closed_online_tasks=len(receipts),closed_prediction_states=sum(len(r.get("config",{}).get("milestones",[])) for r in receipts.values()),
                       scored_closed_states=scores.get("scored"),score_errors=scores.get("errors",[]),worker_failures=failures,
                       controls={k:controls.get(k) for k in ["complete","stage","done","queued","failures"]},
                       latest_training_events=train,execution_status=executions,gpu_csv=gpu,
                       observed_seven_source_note="Previously observed re-evaluation; not a fresh/unseen test",
                       external_access=safe(OUT/"data/external_access.json"),
                       note="Queue or process existence never counts as acceptance. Manual image review, final tables and plot review remain separate.")
            write(OUT/"status.json",value);write(dest/"latest.json",value)
            signature=(len(receipts),scores.get("scored"),len(failures),tuple(sorted((k,v.get("updates")) for k,v in train.items())))
            if signature!=previous:
                print("PAPER_HEALTH",json.dumps(dict(time=time.time(),online=len(receipts),scored=scores.get("scored"),failures=len(failures),training={k:v.get("updates") for k,v in train.items()})),flush=True)
                previous=signature
            iteration+=1;time.sleep(60)
        write(dest/"complete.json",dict(complete=True,ended=time.time(),acceptance=safe(OUT/"acceptance_complete.json")))
if __name__=="__main__":main()
