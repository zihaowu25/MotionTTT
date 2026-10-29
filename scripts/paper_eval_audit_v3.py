"""Typed implementation provenance audit; preserves immutable v2 and all numerical files."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_audit_v2 as old
SOURCE=Path(__file__).resolve()
LegacyChecker=old.Checker
class TypedChecker(LegacyChecker):
    last=None
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.typed_helpers={};TypedChecker.last=self
    def pairs(self,value,origin,category,base=None,current_sources=False):
        if current_sources and isinstance(value,dict):
            cfg=value.get("config",{})
            if isinstance(cfg,dict) and cfg.get("extension_sha256") is not None:
                helper=("scripts/paper_eval_support_worker.py" if cfg.get("nested_support_order") is True
                        else "scripts/paper_eval_extensions.py")
                self.typed_helpers[(origin,cfg["extension_sha256"])]=dict(origin=origin,path=str(ROOT/helper),
                    expected_sha256=cfg["extension_sha256"],nested_support_order=cfg.get("nested_support_order") is True,
                    semantic_role="nested support trajectory helper" if cfg.get("nested_support_order") is True else "control/state/cross-video extension helper")
        return super().pairs(value,origin,category,base,current_sources)
    def dependency(self,path,expected,origin,category,base=None):
        if category=="executed_extension_code" and Path(path)==ROOT/"scripts/paper_eval_extensions.py":
            selected=self.typed_helpers.get((origin,expected))
            if selected is not None:path=selected["path"]
        return super().dependency(path,expected,origin,category,base)
def audit(records,run=old.OUT,verify_seals=False,verify_provenance=False,output=None,cache=None,rehash=False,limit=None):
    original_checker,original_source=old.Checker,old.SOURCE
    try:
        old.Checker=TypedChecker;old.SOURCE=SOURCE
        result=old.audit(records,run,verify_seals,verify_provenance,output,cache,rehash,limit)
    finally:old.Checker=original_checker;old.SOURCE=original_source
    checker=TypedChecker.last
    result.update(schema="paper_manifest_audit_v3",original_v2_source_sha256=old.sha(old.__file__),
        typed_extension_dispatch=True,dispatch_policy="nested_support_order selects paper_eval_support_worker; otherwise paper_eval_extensions; static_loader_sha256 remains separately checked",
        executed_extension_helpers=list(checker.typed_helpers.values()) if checker else [],
        immutable_v2_and_inference_sources_unchanged=True)
    if output:
        old.write(output,result)
        path=Path(output).with_name(Path(output).stem+"_provenance.json")
        provenance=old.raw(path);provenance["typed_extension_helpers"]=result["executed_extension_helpers"]
        provenance["original_v2_source_sha256"]=old.sha(old.__file__);old.write(path,provenance)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--records",type=Path,required=True)
    p.add_argument("--output",type=Path,default=old.OUT/"audit_v3/summary.json")
    p.add_argument("--verify-seals",action="store_true");p.add_argument("--verify-provenance",action="store_true")
    p.add_argument("--require-complete",action="store_true");p.add_argument("--rehash",action="store_true")
    p.add_argument("--limit",type=int);p.add_argument("--hash-cache",type=Path,default=old.OUT/"audit_v2/content_sha_cache.json")
    a=p.parse_args();result=audit(a.records,verify_seals=a.verify_seals,verify_provenance=a.verify_provenance,
        output=a.output,cache=a.hash_cache,rehash=a.rehash,limit=a.limit)
    print(json.dumps({k:result[k] for k in ["expected_states","scanned_states","terminal_states","complete","pending_count","provenance_unique_files","provenance_verified","unique_hashed_inodes","bytes_actually_hashed"]}))
    if result["errors"]:raise SystemExit(1)
    if a.require_complete and not result["complete"]:raise SystemExit(2)
if __name__=="__main__":main()
