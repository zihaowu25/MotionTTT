
"""Explicit-manifest v2 completeness, prediction, and unique-input provenance audit."""
from __future__ import annotations
import argparse,collections,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from motionttt.paths import rebase_dataset_references
from motionttt.evaluation.paper_protocol import sha,write
import ttt_horizon_common as io
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"
SOURCE=Path(__file__).resolve()
HEX=set("0123456789abcdef")
def raw(path):return json.loads(Path(path).read_text())
def sha_string(value):return isinstance(value,str) and len(value)==64 and set(value.lower())<=HEX
def path_like(value):
    return "/" in value or value.startswith(".") or Path(value).suffix.lower() in {
        ".json",".jsonl",".npz",".pt",".pth",".ckpt",".mp4",".pkl",".npy",".csv",".yaml",".yml"}
def manifest(path):
    text=Path(path).read_text()
    if text.lstrip().startswith("["):rows=json.loads(text)
    else:rows=[json.loads(line) for line in text.splitlines() if line.strip()]
    identities=[(r["backbone"],r.get("config_id",r.get("configuration_id")),r.get("case",Path(r["case_json"]).stem),int(r.get("step",r.get("K",0)))) for r in rows]
    if len(set(identities))!=len(rows):raise ValueError("Duplicate declared prediction state")
    return rows

class Checker:
    def __init__(self,run,cache=None,rehash=False):
        self.run=Path(run);self.rehash=rehash;self.cache_path=cache
        self.cache=raw(cache).get("inodes",{}) if cache and Path(cache).is_file() else {}
        self.read_cache={};self.unique_hashes={};self.hash_hits=0;self.hash_bytes=0
        self.deps={};self.seen_json=set();self.provenance_bad=[];self.missing=[];self.directory_refs=[]
        self.case_data={};self.root_cache={};self.historical_sources={}
    def read(self,path):
        p=str(Path(path))
        if p not in self.read_cache:self.read_cache[p]=raw(p)
        return self.read_cache[p]
    def checksum(self,path):
        p=Path(path);st=p.stat()
        key=f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
        if key not in self.unique_hashes:
            if not self.rehash and key in self.cache:
                self.unique_hashes[key]=self.cache[key];self.hash_hits+=1
            else:self.unique_hashes[key]=sha(p);self.hash_bytes+=st.st_size
        return self.unique_hashes[key]
    def resolve(self,path,base=None):
        value=rebase_dataset_references({"path":str(path)})["path"];p=Path(value)
        if p.is_absolute():return p
        candidates=[Path(base).parent/p] if base else []
        candidates += [self.run/p,ROOT/p]
        return next((q for q in candidates if q.exists()),candidates[0])
    def dependency(self,path,expected,origin,category,base=None):
        if not sha_string(expected):return
        p=self.resolve(path,base);key=str(p)
        record=self.deps.setdefault(key,dict(path=key,expected_sha256=expected,origins=[],categories=[]))
        if record["expected_sha256"]!=expected:
            self.provenance_bad.append(dict(path=key,reason="Conflicting declared file checksums",origin=origin));return
        if origin not in record["origins"]:record["origins"].append(origin)
        if category not in record["categories"]:record["categories"].append(category)
    def historical_source(self,path,expected,origin):
        if not sha_string(expected):return
        key=(str(path),expected)
        if key in self.historical_sources:
            record=self.historical_sources[key]
            if origin not in record["origins"]:record["origins"].append(origin)
            return
        record=dict(original_path=str(path),expected_sha256=expected,origins=[origin],
                    role="historical_producer_source_reference")
        self.historical_sources[key]=record
        suffix=Path(path).suffix
        candidates=[self.run/"source_versions"/(expected+suffix),ROOT/path]
        candidate=next((p for p in candidates if p.is_file() and self.checksum(p)==expected),None)
        if candidate is None:
            try:
                body=subprocess.check_output(["git","-C",str(ROOT),"show","92ffced:"+str(path)],stderr=subprocess.DEVNULL)
                if hashlib.sha256(body).hexdigest()==expected:
                    candidate=self.run/"audit_v2/historical_sources"/(expected+suffix)
                    candidate.parent.mkdir(parents=True,exist_ok=True)
                    if not candidate.exists():candidate.write_bytes(body)
                    record["git_object_reference"]="92ffced:"+str(path)
            except subprocess.CalledProcessError:pass
        if candidate is None:
            record["status"]="unverified_historical_source_reference"
            record["reason"]="No SHA-bound archive, matching current bytes, or matching sealed Git object is available"
        else:
            record.update(status="verified_versioned_source",resolved_path=str(candidate),actual_sha256=expected)
            self.dependency(candidate,expected,origin,"historical_source_archive")
    def pairs(self,value,origin,category,base=None,current_sources=False):
        if isinstance(value,list):
            for x in value:self.pairs(x,origin,category,base)
            return
        if not isinstance(value,dict):return
        if isinstance(value.get("path"),str) and sha_string(value.get("sha256")):
            self.dependency(value["path"],value["sha256"],origin,category,base)
        for pk,hk in [("checkpoints","checkpoint_sha256"),("paths","sha256")]:
            if isinstance(value.get(pk),dict) and isinstance(value.get(hk),dict):
                for key,path in value[pk].items():
                    if isinstance(path,str):self.dependency(path,value[hk].get(key),origin,category,base)
        sources=value.get("source_files",{})
        if isinstance(sources,dict):
            for path,expected in sources.items():
                if sha_string(expected):
                    if current_sources:self.dependency(ROOT/path,expected,origin,"executed_source_code")
                    else:self.historical_source(path,expected,origin)
        for key,item in value.items():
            if isinstance(item,str) and path_like(item):
                names=[key+"_sha256"]
                if key.endswith("_path"):names.append(key[:-5]+"_sha256")
                if key.endswith("_file"):names.append(key[:-5]+"_sha256")
                for name in names:
                    if sha_string(value.get(name)):self.dependency(item,value[name],origin,category,base)
            elif isinstance(item,(dict,list)):self.pairs(item,origin,category,base)
    def verify_dependencies(self):
        # Parse only small bound JSON metadata, never GT arrays or model tensors.
        while True:
            fresh=[q for q in self.deps.values() if q["path"] not in self.seen_json]
            if not fresh:break
            for record in fresh:
                p=Path(record["path"]);self.seen_json.add(str(p))
                if not p.exists():
                    record["status"]="missing";self.missing.append(dict(path=str(p),categories=record["categories"]));continue
                if not p.is_file():
                    record["status"]="directory_tree_reference";self.directory_refs.append(record);continue
                actual=self.checksum(p);record["actual_sha256"]=actual;record["bytes"]=p.stat().st_size
                if actual!=record["expected_sha256"]:
                    record["status"]="checksum_mismatch";self.provenance_bad.append(dict(path=str(p),reason="File checksum mismatch"));continue
                record["status"]="verified"
                if p.suffix==".json" and p.stat().st_size<=10*1024**2:
                    try:self.pairs(self.read(p),str(p),"parent_bound_metadata",p)
                    except (ValueError,KeyError,TypeError) as error:
                        self.provenance_bad.append(dict(path=str(p),reason="Malformed bound JSON metadata",error_type=type(error).__name__))
    def frozen_root(self,bone,name):
        key=(bone,name)
        if key not in self.root_cache:
            path=self.run/"frozen"/bone/name/"k00.npz"
            if not path.is_file():return None
            side=path.with_suffix(".json")
            if not side.is_file():return None
            if side.is_file():
                seal=self.read(side)
                if seal.get("complete") is not True or seal.get("labels_read_online") is not False:
                    raise ValueError("Frozen reference is not an approved complete seal")
                if self.checksum(path)!=seal["prediction_sha256"]:raise ValueError("Frozen reference seal mismatch")
            with np.load(path,allow_pickle=False) as z:self.root_cache[key]=z["root_world"].copy()
        return self.root_cache[key]
    def save_cache(self):
        if self.cache_path:write(self.cache_path,dict(schema="unique_inode_sha_cache_v1",inodes=dict(self.cache,**self.unique_hashes),
            rehash_override_supported=True,cache_key="device/inode/size/mtime_ns; existing immutable-file hashes only"))

def audit(records,run=OUT,verify_seals=False,verify_provenance=False,output=None,cache=None,rehash=False,limit=None):
    run=Path(run);items=manifest(records);total=len(items);selected=items if limit is None else items[:limit]
    check=Checker(run,cache,rehash);counts=collections.Counter();bad=[];pending=[];terminal=[];NA=collections.Counter()
    evaluator=sha(ROOT/"motionttt/evaluation/paper_protocol.py");parent_metadata=[]
    if verify_provenance:
        inputs=[(run/"plan.json",["checkpoints"])]
        if run.resolve()==OUT.resolve():inputs += [
            (ROOT/"assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/plan.json",["backbone","source_files"]),
            (ROOT/"assets/runs/gem_meta_formal_v1/plan.json",["backbone"])]
        for plan_path,keys in inputs:
            if plan_path.is_file():
                data=check.read(plan_path);parent_metadata.append(dict(path=str(plan_path),sha256=check.checksum(plan_path)))
                # Bind the parent metadata, but do not recursively hash unrelated training jobs.
                for key in keys:
                    value={"source_files":data[key]} if key=="source_files" else data.get(key,{})
                    check.pairs(value,str(plan_path),"frozen_backbone_or_basis_checkpoint",plan_path)
    migration_proofs=[]
    gate=run/"audit_v2/duomo_path_compatibility_gate.json"
    if verify_provenance and gate.is_file():
        proof=check.read(gate)
        if proof.get("complete") is not True or proof.get("proof",{}).get("original_inference_algorithm_unchanged") is not True:
            bad.append(dict(path=str(gate),reason="DuoMo source-path migration gate incomplete"))
        check.dependency(gate,check.checksum(gate),"approved DuoMo migration gate","source_migration_proof")
        migration_proofs.append(dict(path=str(gate),sha256=check.checksum(gate)))
    for item in selected:
        pp=Path(item["prediction"]);case=Path(item["case_json"]);step=int(item.get("step",item.get("K",0)))
        rp=Path(item.get("online_receipt",pp.parent/"online_receipt.json"));sp=Path(item["output"])
        origin=str(pp)
        if case.is_file():
            if str(case) not in check.case_data:check.case_data[str(case)]=check.read(case)
            desc=check.case_data[str(case)]
            if verify_provenance:
                check.dependency(case,check.checksum(case),"expected case","case_descriptor")
                check.pairs(desc,str(case),"parent_input_GT_camera",case)
        else:
            desc={};counts["pending_case_metadata"]+=1
        if not rp.is_file():
            counts["pending_online_task"]+=1;pending.append(dict(prediction=origin,reason="Online receipt missing"));continue
        online=check.read(rp)
        if not online.get("complete"):
            counts["incomplete_online_task"]+=1;pending.append(dict(prediction=origin,reason="Online task incomplete"));continue
        counts["online_"+str(online.get("status","unknown"))]+=1
        if online.get("labels_read_online") is not False:
            bad.append(dict(path=str(rp),reason="Online label guard missing/invalid"))
        bp=pp.parent/"binding.json"
        binding=check.read(bp) if bp.is_file() else online.get("binding")
        if binding:
            digest=io.digest(binding)
            claimed=online.get("binding_sha256")
            if claimed is not None and claimed!=digest:bad.append(dict(path=str(rp),reason="Online binding digest differs"))
            if not case.is_file() or binding.get("case_sha256")!=check.checksum(case):
                bad.append(dict(path=str(bp),reason="Case binding checksum differs"))
            if binding.get("online_labels_allowed") is not False:bad.append(dict(path=str(bp),reason="Binding allows labels online"))
            if verify_provenance:
                check.pairs(binding,str(bp),"source_checkpoint_and_code",bp,current_sources=True)
                # Extension implementations are explicitly hash-bound configuration fields,
                # rather than entries in the shared base-backbone source_files mapping.
                for field,path in [("extension_sha256","scripts/paper_eval_extensions.py"),
                                   ("static_loader_sha256","scripts/paper_eval_duomo_static_loader.py")]:
                    value=binding.get("config",{}).get(field)
                    if value is not None:check.dependency(ROOT/path,value,str(bp),"executed_extension_code")
        else:bad.append(dict(path=str(rp),reason="Completed task lacks binding"))
        if not sp.is_file():
            counts["pending_score"]+=1;pending.append(dict(prediction=origin,reason="Post-seal score missing"));continue
        score=check.read(sp);status=score.get("status")
        if status in [None,"pending","running","queued","waiting_dependencies"]:
            counts["pending_score"]+=1;pending.append(dict(prediction=origin,reason="Score not terminal"));continue
        counts["score_"+str(status)]+=1
        if status=="ready":
            if not pp.is_file() or not pp.with_suffix(".json").is_file():
                bad.append(dict(path=str(sp),reason="Ready score lacks sealed prediction"));continue
            side=check.read(pp.with_suffix(".json"))
            counts["prediction_"+str(side.get("status","unknown"))]+=1
            if side.get("complete") is not True or side.get("labels_read_online") is not False:
                bad.append(dict(path=str(pp),reason="Prediction seal/label guard invalid"))
            for metric,value in score.get("metrics",{}).items():
                if value is None:NA[metric]+=1
                elif isinstance(value,(float,int)) and not np.isfinite(value):
                    bad.append(dict(path=str(sp),reason="Nonfinite scalar metric",metric=metric))
            if verify_seals:
                try:
                    actual=check.checksum(pp)
                    if actual!=side.get("prediction_sha256") or actual!=score.get("prediction_sha256"):
                        raise ValueError("Prediction/seal/score checksum differs")
                    if score.get("prediction_receipt_sha256")!=check.checksum(pp.with_suffix(".json")):
                        raise ValueError("Score refers to changed prediction receipt")
                    if score.get("case_sha256")!=check.checksum(case):raise ValueError("Score case checksum differs")
                    if score.get("evaluator_sha256")!=evaluator:raise ValueError("Evaluator source differs")
                    if binding and side.get("binding_sha256")!=io.digest(binding):raise ValueError("Prediction binding digest differs")
                    with np.load(pp,allow_pickle=False) as z:
                        root=z["root_world"];frame_ids=z["frame_ids"];times=z["timestamps"]
                        if not np.isfinite(root).all() or len(root)!=len(frame_ids) or len(root)!=len(times):
                            raise ValueError("Invalid prediction root/time")
                        reference=check.frozen_root(item["backbone"],item.get("case",pp.parent.name))
                        if reference is None:
                            pending.append(dict(prediction=origin,reason="Frozen reference pending"));counts["pending_frozen_reference"]+=1;continue
                        if not np.array_equal(root,reference):raise ValueError("Frozen root changed")
                    counts["verified_prediction_seals"]+=1
                except (ValueError,KeyError,FileNotFoundError) as error:
                    bad.append(dict(path=origin,reason=str(error)));continue
            if verify_provenance:
                check.pairs(side,str(pp.with_suffix(".json")),"source_checkpoint_and_input",pp.with_suffix(".json"),current_sources=True)
        else:
            # Explicit terminal failures remain in the denominator; no fake prediction/zero error.
            counts["terminal_failure_without_metric_requirement"]+=1
            if verify_seals and score.get("evaluator_sha256")!=evaluator:
                bad.append(dict(path=str(sp),reason="Failure record evaluator differs"))
            if verify_seals and case.is_file() and score.get("case_sha256")!=check.checksum(case):
                bad.append(dict(path=str(sp),reason="Failure record case checksum differs"))
        terminal.append(dict(prediction=origin,score=str(sp),status=status))
    if verify_provenance:check.verify_dependencies()
    check.save_cache()
    errors=bad+check.provenance_bad
    task_complete=not pending and len(terminal)==total and limit is None
    unverified_history=[r for r in check.historical_sources.values() if r["status"]!="verified_versioned_source"]
    complete=task_complete and not errors and not check.missing and not check.directory_refs and not unverified_history and verify_seals and verify_provenance
    result=dict(schema="paper_manifest_audit_v2",expected_manifest_path=str(Path(records).resolve()),
        expected_manifest_sha256=sha(records),source_sha256=sha(SOURCE),metric_source_sha256=evaluator,
        expected_states=total,scanned_states=len(selected),terminal_states=len(terminal),status_counts=dict(counts),
        task_complete=task_complete,complete=complete,acceptance_ready=complete,verify_seals=verify_seals,
        verify_provenance=verify_provenance,partial_scan=limit is not None,NA_counts=dict(NA),errors=errors,
        missing_provenance=check.missing,directory_references_not_file_hashes=check.directory_refs,
        pending_first100=pending[:100],pending_count=len(pending),provenance_unique_files=len(check.deps),parent_checkpoint_metadata=parent_metadata,approved_source_migration_proofs=migration_proofs,
        provenance_verified=sum(x.get("status")=="verified" for x in check.deps.values()),
        unique_hashed_inodes=len(check.unique_hashes),persistent_hash_cache_hits=check.hash_hits,
        bytes_actually_hashed=check.hash_bytes,original_expected_manifests_untouched=True,
        no_prediction_or_metric_modified=True,unavailable_failure_and_NA_states_retained=True,
        ExtraSampling_fallback_semantics="Prediction sidecar status is authoritative; unused-support online flag is not Frozen fallback",
        historical_source_reference_count=len(check.historical_sources),
        historical_producer_sources_fully_archived=not unverified_history,
        unverified_historical_source_references=unverified_history,
        source_audit_scope="Executed inference source checked against current paths; historical producer hashes resolved as versioned references",
        time=time.time())
    if output:
        output=Path(output);write(output,result)
        write(output.with_name(output.stem+"_provenance.json"),dict(files=list(check.deps.values()),
            historical_source_references=list(check.historical_sources.values()),
            canonical_paths_resolved_without_rewriting_bindings=True,source_sha256=sha(SOURCE)))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--records",type=Path,required=True)
    p.add_argument("--output",type=Path,default=OUT/"audit_v2/summary.json")
    p.add_argument("--verify-seals",action="store_true");p.add_argument("--verify-provenance",action="store_true")
    p.add_argument("--require-complete",action="store_true");p.add_argument("--rehash",action="store_true")
    p.add_argument("--limit",type=int);p.add_argument("--hash-cache",type=Path,default=OUT/"audit_v2/content_sha_cache.json")
    args=p.parse_args();result=audit(args.records,verify_seals=args.verify_seals,verify_provenance=args.verify_provenance,
        output=args.output,cache=args.hash_cache,rehash=args.rehash,limit=args.limit)
    print(json.dumps({k:result[k] for k in ["expected_states","scanned_states","terminal_states","complete","pending_count",
        "provenance_unique_files","provenance_verified","unique_hashed_inodes","bytes_actually_hashed"]}))
    if result["errors"]:raise SystemExit(1)
    if args.require_complete and not result["complete"]:raise SystemExit(2)
if __name__=="__main__":main()
