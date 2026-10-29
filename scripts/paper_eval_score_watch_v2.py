"""Expanded read-only case registry for post-seal CPU scoring.

The numerical metric implementation and all existing sealed scores stay unchanged.
"""
import concurrent.futures,fcntl,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_score_watch as legacy
from ttt_horizon_panel import read,write,sha
OUT=legacy.OUT

def case_registry():
    result={}
    plans=[OUT/"plan.json",OUT/"data/holdout/panel.json",OUT/"data/new_source_repair/formal/panel.json"]
    if not plans[-1].exists():plans.append(OUT/"data/new_source_repair/formal/prototype_panel.json")
    for p in plans:
        if not p.exists():continue
        for row in read(p)["cases"]:
            name=row["name"];path=row["path"]
            if name in result:assert result[name]==path,"Ambiguous case registry"
            result[name]=path
    return result

def score_one(item):
    receipt,case_path,k,spec=item;dest=Path(spec["output"]);prediction=Path(spec["prediction"])
    if dest.exists():
        old=read(dest)
        if prediction.exists():
            side=read(prediction.with_suffix(".json"))
            assert old.get("prediction_sha256")==side["prediction_sha256"],"Stale score/prediction pair"
            assert old.get("evaluator_sha256")==sha(ROOT/"motionttt/evaluation/paper_protocol.py"),"Changed evaluator"
        return None
    if prediction.exists():return legacy.score_one(item)
    cfg=receipt["config"];case=read(case_path)
    panel=case.get("panel") or ("independent_7source" if case.get("split")=="sealed_test" else case["dataset"])
    write(dest,dict(schema="paper_metrics_v1",status=receipt["status"],prediction_status=receipt["status"],
        failure=receipt.get("failure"),metrics={},case=case["name"],id=case["id"],dataset=case["dataset"],panel=panel,
        source_group=case["source_group"],subject=case["subject"],backbone=spec["backbone"],method=cfg["method"],
        basis_type=cfg["basis_type"],variant=cfg.get("variant","default"),train_seed=cfg.get("train_seed"),N=cfg["N"],K=k,step=k,
        training_budget=cfg.get("training_budget",0),sampling_steps=cfg.get("sampling_steps",50),
        configuration_id=cfg["id"],visible_weight=cfg.get("visible_weight"),reference_N=cfg.get("reference_N"),
        reference_K=cfg.get("reference_K"),reference_variant=cfg.get("reference_variant"),
        labels_read_only_in_this_post_seal_process=True,coverage_failure_retained=True))
    return str(dest)

def main():
    dest=OUT/"evaluation";dest.mkdir(exist_ok=True)
    with (dest/"watch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            while True:
                cases=case_registry();items=[];specs=[]
                for rp in sorted((OUT/"predictions").glob("*/*/*/online_receipt.json")):
                    r=read(rp)
                    if not r.get("complete"):continue
                    bone=rp.parts[-4];cfg=r["config"];name=rp.parent.name
                    if name not in cases:continue
                    for k in cfg["milestones"]:
                        output=dest/bone/cfg["id"]/name/f"k{k:02d}.json"
                        spec=dict(case_json=cases[name],prediction=str(rp.parent/f"k{k:02d}.npz"),output=str(output),
                                  backbone=bone,step=k,config=cfg,online_receipt=str(rp))
                        specs.append(spec)
                        if not output.exists():items.append((r,cases[name],k,spec))
                temp=OUT/"evaluation_records.jsonl.partial"
                temp.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in specs));temp.replace(OUT/"evaluation_records.jsonl")
                errors=[];count=0
                for item,future in zip(items,[pool.submit(score_one,x) for x in items]):
                    try:count+=bool(future.result())
                    except Exception as e:
                        spec=item[3];record=dict(prediction=spec["prediction"],error=repr(e),traceback=traceback.format_exc())
                        errors.append(record)
                        write(dest/"errors"/(spec["backbone"]+"__"+spec["config"]["id"]+"__"+Path(item[1]).stem+f"__k{item[2]:02d}.json"),record)
                status=dict(expected_from_closed_tasks=len(specs),scored=sum(Path(x["output"]).exists() for x in specs),
                            newly_scored=count,errors=errors,updated=time.time(),complete=False,
                            case_registry_size=len(cases),watcher_source_sha256=sha(__file__))
                write(dest/"status.json",status)
                print("PAPER_SCORE_V2",len(specs),count,len(errors),flush=True)
                if (OUT/"inference_all_complete.json").exists():
                    assert not errors
                    write(dest/"complete.json",dict(complete=True,expected=len(specs),
                          all_scored=all(Path(x["output"]).exists() for x in specs),ended=time.time(),source_sha256=sha(__file__)))
                    return
                time.sleep(45)
if __name__=="__main__":main()
