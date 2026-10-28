
"""Finite ready-task queue for the explicitly sealed paper extensions."""
from __future__ import annotations
import argparse,collections,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_extensions as e
import paper_eval_worker as w
import ttt_horizon_common as io
OUT=e.EXT
SOURCE=Path(__file__).resolve()
_VERIFIED=set()

def template_state(bone):
    return dict(id="state10_locked",method="state_optimization",basis_type="fixed",train_seed=None,N=0,
        training_budget=0,variant="default",visible_weight=1. if bone=="genmo" else 0.,
        loss_mode="full2d",sampling_steps=50,milestones=[0,10],reference_N=2,reference_K=3,
        reference_variant="default",extension_sha256=e.extension_sha(),
        state_lr_source="train24 locked_config; unavailable until calibration seal")

def prepare():
    e.prepare();main=e.read(e.OUT/"plan.json")
    cases=[r for r in main["cases"] if r["dataset"]=="bedlam" and r["panel"]=="observed_development"]
    assert len(cases)==224
    tasks=[];scores=[]
    for bone in ["duomo","genmo"]:
        groups=[("cross-video",e.cross_configs(bone)),("static",e.static_configs(bone)),
                ("state",[template_state(bone)])]
        if bone=="genmo":groups.append(("control-infer",e.control_configs()))
        for stage,configs in groups:
            for cfg in configs:
                for record in cases:
                    taskid=io.digest([bone,cfg["id"],record["name"]])[:24]
                    folder=e.OUT/"predictions"/bone/cfg["id"]/record["name"]
                    task=dict(task_id=taskid,backbone=bone,stage=stage,configuration_id=cfg["id"],
                        case=record["name"],case_json=record["path"],case_sha256=io.sha(record["path"]),
                        input_status=record["input_status"].get(bone),config_template=cfg,
                        online_receipt=str(folder/"online_receipt.json"))
                    tasks.append(task)
                    for k in cfg["milestones"]:
                        row=dict(case_json=record["path"],prediction=str(folder/f"k{k:02d}.npz"),step=k,
                            backbone=bone,config_id=cfg["id"],configuration_id=cfg["id"],
                            output=str(e.OUT/"evaluation"/bone/cfg["id"]/record["name"]/f"k{k:02d}.json"),
                            status="pending",id=record["id"],case=record["name"],panel=record["panel"],
                            dataset=record["dataset"],method=cfg["method"],variant=cfg["variant"],N=cfg["N"],K=k,
                            train_seed=cfg.get("train_seed"),training_budget=cfg["training_budget"],sampling_steps=50,
                            visible_weight=cfg["visible_weight"],reference_N=cfg.get("reference_N",2),
                            reference_K=cfg.get("reference_K",3),reference_variant=cfg.get("reference_variant","default"))
                        scores.append(row)
    counts=collections.Counter((x["backbone"],x["stage"]) for x in tasks)
    values=dict(schema="paper_extension_finite_queue_v1",complete=True,source_sha256=io.sha(SOURCE),
        extension_sha256=e.extension_sha(),worker_sha256=io.sha(w.__file__),main_plan_sha256=io.sha(e.OUT/"plan.json"),
        cross_video_plan_sha256=io.sha(OUT/"cross_video_plan.json"),
        calibration_plan_sha256=io.sha(OUT/"state_calibration/plan.json"),
        prediction_manifest=str(OUT/"expected_predictions.json"),tasks=tasks,
        counts={f"{b}/{s}":n for (b,s),n in sorted(counts.items())},
        expected_online_receipts=len(tasks),expected_prediction_receipts=len(scores),
        parameter_selection="No output metric used for task creation; State LR locks on train24 only",
        all_224_retained=True)
    path=OUT/"task_plan.json"
    if path.exists():assert e.read(path)==values,"Extension task plan changed"
    else:io.write(path,values)
    path=OUT/"expected_predictions.json"
    if path.exists():assert e.read(path)==scores
    else:io.write(path,scores)
    print("EXTENSION_TASKS_SEALED",values["counts"],len(tasks),len(scores),flush=True)
    return values

def bound():
    path=OUT/"task_plan.json";p=e.read(path)
    assert p["source_sha256"]==io.sha(SOURCE)
    assert p["extension_sha256"]==e.extension_sha()
    assert p["worker_sha256"]==io.sha(w.__file__)
    assert p["main_plan_sha256"]==io.sha(e.OUT/"plan.json")
    assert p["cross_video_plan_sha256"]==io.sha(OUT/"cross_video_plan.json")
    assert p["calibration_plan_sha256"]==io.sha(OUT/"state_calibration/plan.json")
    return p

def ready(task):
    bone=task["backbone"];cfg=task["config_template"]
    if task["stage"]=="state":
        path=OUT/"state_calibration"/bone/"locked_config.json"
        return path.is_file() and e.read(path).get("complete") is True
    if task["stage"]=="control-infer":
        import paper_eval_controls as controls
        if cfg["control_variant"]=="M11":return True
        path=controls.path_for(cfg["control_variant"],cfg["train_seed"])/"final.complete.json"
        return path.is_file() and e.read(path).get("complete") is True
    if task["stage"]=="static":
        if bone=="genmo":
            import paper_eval_controls as controls
            path=controls.path_for("Static",cfg["train_seed"])/"final.complete.json"
            return path.is_file() and e.read(path).get("complete") is True
        import paper_eval_duomo_static as controls
        path=controls.OUT/"training"/f"seed{cfg['train_seed']}"/"receipt.json"
        return path.is_file() and e.read(path).get("complete") is True
    return True

def verified_done(task):
    path=Path(task["online_receipt"])
    if str(path) in _VERIFIED:return True
    if not path.exists():return False
    receipt=e.read(path)
    if not receipt.get("complete"):return False
    assert receipt["case"]==task["case"] and receipt["backbone"]==task["backbone"]
    assert receipt.get("labels_read_online") is False
    binding=e.read(path.parent/"binding.json")
    assert binding["case_sha256"]==task["case_sha256"] and binding["case"]==task["case"]
    assert binding["config"]["extension_sha256"]==e.extension_sha()
    assert binding["source_files"]["scripts/paper_eval_worker.py"]==io.sha(w.__file__)
    assert receipt.get("binding_sha256",io.digest(receipt.get("binding",{})))==io.digest(binding)
    actual=binding["config"]
    for key,value in task["config_template"].items():
        if key!="state_lr_source":assert actual[key]==value,(key,actual.get(key),value)
    for pred in receipt.get("predictions",{}).values():
        assert io.sha(pred["path"])==pred["prediction_sha256"]
    _VERIFIED.add(str(path))
    return True

def run(args):
    plan=bound()
    if args.stages is None:args.stages=["cross-video","control-infer","static","state"]
    tasks=[t for t in plan["tasks"] if t["backbone"]==args.backbone and t["stage"] in args.stages]
    if args.cases:tasks=[t for t in tasks if t["case"] in args.cases]
    if args.train_seeds:tasks=[t for t in tasks if t["config_template"].get("train_seed") in args.train_seeds]
    if args.variants:tasks=[t for t in tasks if t["config_template"].get("control_variant") in args.variants]
    tasks=sorted(tasks,key=lambda t:(args.stages.index(t["stage"]),io.digest([args.gpu,t["task_id"]])))
    devices=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    uuid={int(line.split(",")[0]):line.split(",")[1].strip() for line in devices.splitlines()}[args.gpu]
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    directory=OUT/"execution"/f"{args.backbone}_gpu{args.gpu}"
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(task_plan_sha256=io.sha(OUT/"task_plan.json"),queue_sha256=io.sha(SOURCE),
            extension_sha256=e.extension_sha(),backbone=args.backbone,gpu_uuid=uuid,stages=args.stages,
            cases=args.cases,train_seeds=args.train_seeds,variants=args.variants)
        bp=directory/"binding.json"
        if bp.exists():assert e.read(bp)==identity,"Queue resume binding differs"
        else:io.write(bp,identity)
        runtime=None;timings=[];started=time.monotonic();interrupted=False
        try:
            while True:
                pending=[];blocked=[];busy=0;executed=0
                for task in tasks:
                    if verified_done(task):continue
                    pending.append(task)
                    if not ready(task):blocked.append(task);continue
                    if runtime is None:runtime=e.ExtensionRuntime(args.backbone)
                    case=e.read(task["case_json"]);case["_case_path"]=task["case_json"];case["backbone"]=args.backbone
                    assert io.sha(task["case_json"])==task["case_sha256"],"Case binding changed"
                    cfg=(e.state_configs(args.backbone)[0] if task["stage"]=="state" else task["config_template"])
                    start=time.monotonic()
                    try:
                        result=(e.run_once(runtime,case,cfg) if task["stage"] in ["static","state"]
                                else runtime.run(case,cfg))
                    except BlockingIOError:busy+=1;continue
                    elapsed=time.monotonic()-start;executed+=1
                    timing=dict(task_id=task["task_id"],case=task["case"],configuration_id=cfg["id"],stage=task["stage"],
                        seconds=elapsed,status=result["status"],peak_memory_GiB=result.get("peak_memory_GiB"),
                        actual_updates=[x.get("actual_updates") for x in result.get("predictions",{}).values()],
                        labels_read_online=False,online_receipt_sha256=io.sha(task["online_receipt"]))
                    timings.append(timing);io.write(directory/"task_costs"/(task["task_id"]+".json"),timing)
                    print("EXTENSION_QUEUE_DONE",args.backbone,args.gpu,task["case"],cfg["id"],result["status"],round(elapsed,3),flush=True)
                    io.write(directory/"status.json",dict(complete=False,status="running",pid=os.getpid(),binding=identity,
                        last_task=timing,elapsed_seconds=time.monotonic()-started))
                remaining=[t for t in tasks if not verified_done(t)]
                costs=[e.read(p) for p in (directory/"task_costs").glob("*.json")] if (directory/"task_costs").exists() else []
                stages={}
                for stage in args.stages:
                    values=[c["seconds"] for c in costs if c["stage"]==stage]
                    stages[stage]=dict(measured_tasks=len(values),total_worker_seconds=sum(values),
                        median_seconds=float(__import__("statistics").median(values)) if values else None,
                        complete_tasks=sum(verified_done(t) for t in tasks if t["stage"]==stage),
                        expected_tasks=sum(t["stage"]==stage for t in tasks))
                io.write(directory/"cost_summary.json",dict(complete=not remaining,binding=identity,stages=stages,
                    wall_seconds=time.monotonic()-started,units="Actual wall time incl GPU work, export, IO and binding validation; no synthetic utilization load",
                    accuracy="Independent post-seal metrics are stored in expected_predictions.json outputs; no score used for queue choice"))
                if not remaining:
                    io.write(directory/"status.json",dict(complete=True,status="complete",pid=os.getpid(),binding=identity,
                        expected_tasks=len(tasks),elapsed_seconds=time.monotonic()-started));return 0
                ready_remaining=[t for t in remaining if ready(t)]
                if not ready_remaining:
                    io.write(directory/"status.json",dict(complete=False,status="waiting_dependencies",pid=os.getpid(),
                        binding=identity,pending=len(remaining),blocked_tasks=[t["task_id"] for t in remaining],
                        released_gpu=True,exit_code=75));return 75
                io.write(directory/"status.json",dict(complete=False,status="waiting_active_task_locks",pid=os.getpid(),
                    binding=identity,pending=len(remaining),busy=busy))
                time.sleep(30)
        except BaseException as error:
            io.write(directory/"status.json",dict(complete=False,status="failed",pid=os.getpid(),binding=identity,
                error=repr(error),elapsed_seconds=time.monotonic()-started));raise
        finally:
            if runtime is not None:runtime.a.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["prepare","run"])
    p.add_argument("--backbone",choices=["duomo","genmo"]);p.add_argument("--gpu",type=int,choices=range(8))
    p.add_argument("--stages",nargs="+",choices=["cross-video","control-infer","static","state"])
    p.add_argument("--cases",nargs="+");p.add_argument("--train-seeds",type=int,nargs="+",choices=[11,29,47])
    p.add_argument("--variants",nargs="+",choices=["M00","M10","M01","M11"]);args=p.parse_args()
    if args.command=="prepare":prepare();return
    if args.backbone is None or args.gpu is None:p.error("run requires --backbone and --gpu")
    raise SystemExit(run(args))
if __name__=="__main__":main()
