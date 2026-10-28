"""Finite-manifest completeness audit. Missing tasks never become completed work."""
import argparse,json,sys,time
import numpy as np
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from ttt_horizon_panel import read,write,sha
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"

def expectations():
    rows=[json.loads(x) for x in (OUT/"expected_primary_records.jsonl").read_text().splitlines() if x.strip()]
    for line in (OUT/"expected_auxiliary_records.jsonl").read_text().splitlines():
        if not line.strip():continue
        x=json.loads(line);bone=x["backbone"];name=x["case"];tag=x["configuration_id"];k=x["step"]
        c=read(x["case_path"]);seed=int(tag.split("_s")[1].split("_")[0]) if tag.startswith("meta_s") else None
        method="meta" if seed else "extra_sampling" if tag=="extra_sampling100" else "fixed"
        cfg=dict(id=tag,N=x["N"],method=method,basis_type="meta" if seed else "fixed",train_seed=seed,
                 variant="default",training_budget=1024 if seed else 0,sampling_steps=100 if method=="extra_sampling" else 50,
                 visible_weight=0. if bone=="duomo" else 1.)
        dest=OUT/"predictions"/bone/tag/name
        rows.append(dict(backbone=bone,case_json=x["case_path"],case=name,config=cfg,config_id=tag,
                         prediction=str(dest/f"k{k:02d}.npz"),output=str(OUT/"evaluation"/bone/tag/name/f"k{k:02d}.json"),
                         online_receipt=str(dest/"online_receipt.json"),step=k,panel=c.get("panel","independent_7source"),stage=x["kind"]))
    rows.extend(read(OUT/"extensions/expected_predictions.json"))
    identities=[(x["backbone"],x.get("config_id",x.get("configuration_id")),x.get("case",Path(x["case_json"]).stem),x["step"]) for x in rows]
    assert len(set(identities))==len(identities),"Duplicated predeclared prediction state"
    return rows

def audit(verify_seals=False):
    hash_cache={};root_cache={}
    def content_sha(path):
        path=Path(path);st=path.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
        if key not in hash_cache:hash_cache[key]=sha(path)
        return hash_cache[key]
    def frozen_root(bone,name):
        key=(bone,name)
        if key not in root_cache:
            with np.load(OUT/'frozen'/bone/name/'k00.npz',allow_pickle=False) as z:root_cache[key]=z['root_world'].copy()
        return root_cache[key]

    rows=expectations();manifest=OUT/"expected_all_records.jsonl"
    body="".join(json.dumps(x,sort_keys=True)+"\n" for x in rows)
    if manifest.exists():assert manifest.read_text()==body,"Expected target manifest changed"
    else:manifest.write_text(body)
    statuses=Counter();missing=[];bad=[];scores=0
    for x in rows:
        rp=Path(x["online_receipt"] if "online_receipt" in x else Path(x["prediction"]).parent/"online_receipt.json")
        if not rp.exists():statuses["pending_online_task"]+=1;missing.append(x);continue
        r=read(rp)
        if not r.get("complete"):statuses["incomplete_online_task"]+=1;missing.append(x);continue
        if r.get("labels_read_online") is not False:bad.append(dict(path=str(rp),reason="Missing/invalid label guard receipt"))
        status=r.get("status","unknown");statuses["online_"+status]+=1
        sp=Path(x["output"])
        if sp.exists():
            scores+=1;v=read(sp);statuses["score_"+str(v.get("status"))]+=1
            if verify_seals and Path(x["prediction"]).exists():
                pp=Path(x["prediction"]);side=read(pp.with_suffix(".json"))
                assert content_sha(pp)==side["prediction_sha256"]==v["prediction_sha256"],("Prediction/score SHA differs",str(pp))
                assert v["evaluator_sha256"]==sha(ROOT/"motionttt/evaluation/paper_protocol.py"),"Evaluator source changed"
                assert v["case_sha256"]==sha(x["case_json"]),"Case source changed"
                with np.load(pp,allow_pickle=False) as z:
                    assert np.array_equal(z["root_world"],frozen_root(x["backbone"],pp.parent.name)),("Frozen root changed",str(pp))
                statuses["verified_prediction_seals"]+=1
        else:statuses["pending_score"]+=1
    summary=dict(schema="paper_manifest_completeness_v1",time=time.time(),expected=len(rows),closed_online_states=len(rows)-len(missing),
                 scored=scores,status_counts=dict(statuses),bad_receipts=bad,complete=not missing and not bad and scores==len(rows),
                 expected_manifest_sha256=sha(manifest),pending_first20=missing[:20],external_reference_track_separate=True,
                 verify_seals=verify_seals,unique_hashed_inodes=len(hash_cache))
    write(OUT/"completeness.json",summary)
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--verify-seals",action="store_true");parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args();x=audit(args.verify_seals)
    if args.require_complete:assert x["complete"],"Evaluation target is not complete"
    print(json.dumps({k:v for k,v in x.items() if k not in ["pending_first20","bad_receipts"]},sort_keys=True))
