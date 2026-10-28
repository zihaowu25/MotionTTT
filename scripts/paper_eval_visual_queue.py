"""Bounded CPU export queue for preselected and explicitly posthoc worst cases."""
import argparse,concurrent.futures,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from ttt_horizon_panel import read,write,sha
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"

def ready(spec):
    for cfg,k in [("fixed_n2_default",0),("fixed_n2_default",3),(spec.get("candidate","meta_s11_n2_default"),3)]:
        p=OUT/"predictions"/spec["backbone"]/cfg/spec["case"]/"online_receipt.json"
        if not p.exists() or not read(p).get("complete"):return False
        score=OUT/"evaluation"/spec["backbone"]/cfg/spec["case"]/f"k{k:02d}.json"
        if not score.exists():return False
    return True

def export(spec):
    bone=spec["backbone"];name=spec["case"];candidate=spec.get("candidate","meta_s11_n2_default")
    out=OUT/"visualization"/bone/(name+"__"+candidate)
    out.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,str(ROOT/"scripts/paper_eval_visualize.py"),"--backbone",bone,"--case",name,"--candidate",candidate,"--output",str(out)]
    with (out/"worker.log").open("a") as log:
        start=time.time();p=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1"),stdout=log,stderr=subprocess.STDOUT)
    write(out/"exit.json",dict(exit_code=p.returncode,command=cmd,started=start,ended=time.time(),selection=spec))
    if p.returncode:raise RuntimeError("Visual export failed: "+str(out))
    return dict(**spec,export=str(out/"export.json"),export_sha256=sha(out/"export.json"))

def worst_plan():
    target=OUT/"visual_audit/worst_selection.json"
    if target.exists():return read(target)["selected"]
    cases=[x for x in read(OUT/"plan.json")["cases"] if x["dataset"]=="bedlam"]
    expected=[OUT/"evaluation"/bone/cfg/x["name"]/f"k{k:02d}.json"
              for bone in ["duomo","genmo"] for cfg,k in [("fixed_n2_default",0)]+[(f"meta_s{s}_n2_default",3) for s in [11,29,47]] for x in cases]
    if not all(x.exists() for x in expected):return None
    selected=[];evidence=[]
    for bone in ["duomo","genmo"]:
        for metric in ["PVE_H_Full_mm","PVE_Clear_Full_mm"]:
            candidates=[]
            for x in cases:
                b=read(OUT/"evaluation"/bone/"fixed_n2_default"/x["name"]/"k00.json")
                base=b.get("metrics",{}).get(metric)
                if base is None:continue
                for seed in [11,29,47]:
                    cfg=f"meta_s{seed}_n2_default";p=OUT/"evaluation"/bone/cfg/x["name"]/"k03.json";v=read(p)
                    error=v.get("metrics",{}).get(metric)
                    if error is not None:candidates.append((float(error-base),sha(p),x,cfg,str(p)))
            assert candidates,"No evaluable worst-case population"
            harm,_,case,cfg,path=max(candidates,key=lambda x:(x[0],x[1]))
            spec=dict(backbone=bone,case=case["name"],case_path=case["path"],candidate=cfg,selection="posthoc_worst_"+metric,
                      error_increase_mm=harm,score_path=path,score_sha256=sha(path))
            selected.append(spec);evidence.append(dict(metric=metric,population=len(candidates)))
    write(target,dict(selected=selected,evidence=evidence,rule="Maximum K3 Meta minus Frozen error across all conditions and all three seeds; no excluded failures",
                      predeclared_rule=sha(OUT/"visual_audit/selection_plan.json"),official_benchmark=False))
    return selected

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);args=p.parse_args();assert 1<=args.workers<=4
    directory=OUT/"visual_audit";directory.mkdir(exist_ok=True)
    with (directory/"export_queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        binding=dict(renderer_sha256=sha(ROOT/"scripts/paper_eval_visualize.py"),queue_sha256=sha(__file__),selection_sha256=sha(directory/"selection_plan.json"),workers=args.workers)
        if (directory/"queue_binding.json").exists():assert read(directory/"queue_binding.json")==binding
        else:write(directory/"queue_binding.json",binding)
        initial=read(directory/"selection_plan.json")["preselected"];pending=[dict(x,candidate="meta_s11_n2_default",selection="predeclared_SHA") for x in initial]
        done={};active={};worst_added=False
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            while pending or active or not worst_added:
                assert sha(ROOT/"scripts/paper_eval_visualize.py")==binding["renderer_sha256"],"Renderer changed"
                if not worst_added:
                    extra=worst_plan()
                    if extra is not None:pending.extend(extra);worst_added=True
                for future,spec in list(active.items()):
                    if future.done():
                        result=future.result();done[spec["backbone"]+"/"+spec["case"]+"/"+spec["candidate"]]=result;del active[future]
                keys=set(done)|{x["backbone"]+"/"+x["case"]+"/"+x["candidate"] for x in active.values()}
                waiting=[]
                for spec in pending:
                    key=spec["backbone"]+"/"+spec["case"]+"/"+spec["candidate"]
                    if key in keys:continue
                    if len(active)<args.workers and ready(spec):
                        active[pool.submit(export,spec)]=spec;keys.add(key)
                    else:waiting.append(spec)
                pending=waiting
                write(directory/"export_queue_status.json",dict(complete=False,done=len(done),active=len(active),waiting=len(pending),worst_selected=worst_added,updated=time.time(),actual_image_inspection=False,exports=list(done.values())))
                if pending or active or not worst_added:time.sleep(30)
        write(directory/"export_queue_status.json",dict(complete=True,done=len(done),active=0,waiting=0,worst_selected=True,updated=time.time(),actual_image_inspection=False,exports=list(done.values()),binding=binding))
if __name__=="__main__":main()

