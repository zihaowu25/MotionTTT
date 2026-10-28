"""Finite auxiliary queue after the same card finishes primary paper inference."""
import argparse,fcntl,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from ttt_horizon_panel import read,write,sha
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"

def main():
    p=argparse.ArgumentParser();p.add_argument("--backbone",required=True,choices=["duomo","genmo"])
    p.add_argument("--gpu",type=int,required=True);p.add_argument("--wait-primary",action="store_true")
    p.add_argument("--stages",nargs="+",choices=["holdout","holdout-sampling","supports"],default=["holdout","holdout-sampling","supports"])
    args=p.parse_args();assert 0<=args.gpu<8
    line=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    uuid={int(x.split(",")[0]):x.split(",")[1].strip() for x in line.splitlines()}[args.gpu]
    out=OUT/"execution"/f"aux_{args.backbone}_gpu{args.gpu}";out.mkdir(parents=True,exist_ok=True)
    files=["scripts/paper_eval_worker.py","scripts/paper_eval_panel_worker.py","scripts/paper_eval_support_worker.py",str(Path(__file__).relative_to(ROOT))]
    binding=dict(backbone=args.backbone,gpu_uuid=uuid,stages=args.stages,wait_primary=args.wait_primary,
                 sources={x:sha(ROOT/x) for x in files},primary_plan_sha256=sha(OUT/"plan.json"),
                 holdout_plan_sha256=sha(OUT/"data/holdout/panel.json"),support_plan_sha256=sha(OUT/"data/supports/panel.json"),
                 expected_manifest_sha256=sha(OUT/"expected_auxiliary_records.jsonl"))
    with (out/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"binding.json").exists():assert read(out/"binding.json")==binding
        else:write(out/"binding.json",binding)
        if args.wait_primary:
            target=OUT/"execution"/f"{args.backbone}_gpu{args.gpu}"
            while not read(target/"status.json").get("complete"):
                for failed in target.glob("*.exit.json"):
                    assert read(failed)["exit_code"]==0,"Primary worker failed; investigate before auxiliary"
                write(out/"status.json",dict(complete=False,stage="waiting_primary",dependency=str(target/"status.json"),updated=time.time()))
                time.sleep(30)
        for stage in args.stages:
            exit_path=out/(stage+".exit.json")
            if exit_path.exists():assert read(exit_path)["exit_code"]==0;continue
            while True:
                if stage.startswith("holdout"):
                    gates=[OUT/f"preflight/holdout_{args.backbone}_acceptance.json"]
                    ready=all(x.exists() and read(x).get("passed") for x in gates)
                else:
                    gates=[OUT/f"preflight/support_n4/{args.backbone}_acceptance.json"]
                    ready=all(x.exists() and read(x).get("passed") for x in gates)
                    records=read(OUT/"data/supports/panel.json")["cases"]
                    pending=[x["name"] for x in records if not (OUT/"data/supports/prepared"/args.backbone/x["name"]/"receipt.json").exists()]
                    ready=ready and not pending
                if ready:break
                write(out/"status.json",dict(complete=False,stage="waiting_"+stage,dependencies=[str(x) for x in gates],updated=time.time()))
                time.sleep(30)
            assert all(sha(ROOT/x)==h for x,h in binding["sources"].items()),"Auxiliary source changed"
            if stage=="supports":
                script="scripts/paper_eval_support_worker.py";panel=OUT/"data/supports/panel.json";which="main"
            else:
                script="scripts/paper_eval_panel_worker.py";panel=OUT/"data/holdout/panel.json";which="main" if stage=="holdout" else "sampling"
            cmd=[sys.executable,str(ROOT/script),"--backbone",args.backbone,"--plan",str(panel),"--stage",which,"--queue","--rank",str(args.gpu)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
            with (out/(stage+".log")).open("a") as log:
                begin=time.time();child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(out/"status.json",dict(complete=False,stage=stage,pid=child.pid,supervisor_pid=os.getpid(),started=begin,gpu_uuid=uuid))
                code=child.wait()
            write(exit_path,dict(exit_code=code,command=cmd,started=begin,ended=time.time(),binding=binding))
            if code:raise SystemExit(code)
        write(out/"status.json",dict(complete=True,ended=time.time(),binding=binding))

if __name__=="__main__":main()
