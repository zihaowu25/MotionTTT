
"""Isolated DuoMo Static loader retaining the exact training A0/W pair.

The original extension110 and all Fixed/Meta/GENMO branches remain unchanged.
Only new DuoMo Static inference uses this explicit initialization migration.
"""
from __future__ import annotations
import argparse,copy,fcntl,hashlib,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import numpy as np
import torch
import paper_eval_extensions as extension
import ttt_horizon_common as io
import ttt_support_infer as support
SOURCE=Path(__file__).resolve()
OUT=extension.EXT/"duomo_static_loader_v1"
AUDIT=extension.OUT/"controls/initialization_provenance.json"
AUDIT_SHA="52daf8a25e2d0bb3f57f48e91dc6f77046b1aee1f7e5c677470ff8931f801c22"

def raw_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def audit():
    if io.sha(AUDIT)!=AUDIT_SHA:raise ValueError("Approved initialization audit changed")
    value=extension.read(AUDIT)
    assert value["schema"]=="paper_evaluation_initialization_provenance_v1" and value["basis_seed"]==20261005
    return value

def check_basis_pair(basis,runtime_fixed,seed):
    proof=audit();target=proof["qr_cpu_replays"]["duomo"]["1"]
    actual=proof["duomo_per_seed"][str(seed)]
    assert tuple(basis.shape)==tuple(runtime_fixed.shape)==(512,96)
    assert basis.dtype==runtime_fixed.dtype==torch.float32
    assert torch.isfinite(basis).all() and torch.isfinite(runtime_fixed).all()
    assert raw_sha(basis)==target["raw_sha256"]==actual["new_Static_implementation_expected_A0_raw_sha256"]
    assert support.tree_sha(basis)==target["tree_sha256"]
    reference=proof["current_Fixed_actual_bindings"]["duomo"]
    assert raw_sha(runtime_fixed)==reference["raw_sha256_from_matching_replay"]
    assert support.tree_sha(runtime_fixed)==reference["actual_basis_tree_sha256"]
    assert actual["plan_order_matches_Meta_all1024"] and actual["accepted_order_count"]==1024
    difference=basis.detach().cpu().double()-runtime_fixed.detach().cpu().double()
    max_abs=float(difference.abs().max())
    relative=float(difference.norm()/runtime_fixed.detach().cpu().double().norm())
    expected=proof["pairwise_numeric_differences_float64"]["duomo"]["1_vs_4"]
    # Hashes establish exact provenance; diagnostics must agree with the sealed audit.
    assert np.isclose(max_abs,expected["max_abs"],rtol=1e-9,atol=1e-15)
    assert np.isclose(relative,expected["relative_l2"],rtol=1e-9,atol=1e-15)
    return dict(actual_Static_basis_raw_sha256=raw_sha(basis),actual_Static_basis_tree_sha256=support.tree_sha(basis),
        runtime_Fixed_basis_raw_sha256=raw_sha(runtime_fixed),runtime_Fixed_basis_tree_sha256=support.tree_sha(runtime_fixed),
        maximum_abs_difference=max_abs,relative_l2_difference=relative,
        bitwise_identical_to_runtime_Fixed=torch.equal(basis.cpu(),runtime_fixed.cpu()),
        same_QR_seed_algorithm=True,QR_seed=20261005,
        policy="Load original checkpoint A0 and trained shared W as an immutable pair; do not re-pair W with Runtime Fixed A0",
        audit_sha256=AUDIT_SHA,audited_difference=expected,
        Meta_order_sha256=actual["accepted_order_sha256"],
        direct_Meta_initial_tensor_available=False)

def configs():
    return [dict(cfg,static_loader_sha256=io.sha(SOURCE),static_initialization_audit_sha256=AUDIT_SHA,
                 static_basis_source="Original fixed training A0 stored in the same checkpoint as shared W")
            for cfg in extension.static_configs("duomo")]

class StaticRuntime(extension.ExtensionRuntime):
    def checkpoint(self,cfg):
        if self.bone!="duomo" or cfg["method"]!="static":
            return super().checkpoint(cfg)
        assert cfg["extension_sha256"]==extension.extension_sha()
        assert cfg["static_loader_sha256"]==io.sha(SOURCE)
        assert cfg["static_initialization_audit_sha256"]==AUDIT_SHA
        import paper_eval_duomo_static as controls
        plan,_=controls.bound();proof=audit()
        assert io.sha(controls.OUT/"plan.json")==proof["duomo_Static_plan_sha256"]
        seed=int(cfg["train_seed"]);path=controls.OUT/"training"/f"seed{seed}"/"final.pt"
        receipt=extension.read(path.parent/"receipt.json")
        assert receipt["complete"] and receipt["optimizer_updates"]==1024 and receipt["exact_meta_accepted_order"]
        assert io.sha(path)==receipt["checkpoint_sha256"]
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["binding"]==controls.binding(seed) and state["final"]
        assert state["step"]==1024
        assert state["static"] is not None and state["static"].shape==(512,96) and torch.isfinite(state["static"]).all()
        paired=check_basis_pair(state["basis"],self.a0,seed)
        # Retain Runtime.a0 unchanged so subsequent Fixed and Meta branches are untouched.
        original_fixed=support.tree_sha(self.a0)
        self.a.basis=state["basis"].to(self.device).detach()
        self.static_weight=state["static"].to(self.device).detach()
        assert support.tree_sha(self.a0)==original_fixed and support.tree_sha(self.a.basis)==paired["actual_Static_basis_tree_sha256"]
        return dict(path=str(path),sha256=io.sha(path),type="static",updates=1024,
            static_loader_sha256=io.sha(SOURCE),static_initialization_audit_sha256=AUDIT_SHA,
            static_training_plan_sha256=io.sha(controls.OUT/"plan.json"),basis_provenance=paired,
            actual_basis_source="checkpoint basis tensor, unchanged by Static training",
            source_migration="DuoMo Static loader only; original extension110 remains immutable")

def prepare():
    proof=audit();parent_path=extension.EXT/"task_plan.json";parent=extension.read(parent_path)
    assert parent["extension_sha256"]==extension.extension_sha()
    previous=[t for t in parent["tasks"] if t["backbone"]=="duomo" and t["stage"]=="static"]
    assert len(previous)==672
    cfgs={x["id"]:x for x in configs()};tasks=[]
    for old in previous:
        new=copy.deepcopy(old);new["config_template"]=cfgs[old["configuration_id"]]
        tasks.append(new)
    value=dict(schema="paper_duomo_Static_loader_migration_v1",source_sha256=io.sha(SOURCE),
        original_extension_sha256=extension.extension_sha(),parent_task_plan_sha256=io.sha(parent_path),
        initialization_audit_sha256=AUDIT_SHA,duomo_Static_training_plan_sha256=proof["duomo_Static_plan_sha256"],
        scope="Only DuoMo Static checkpoint loading; retain exact trained A0/W pair",
        original_Static_task_ids=[t["task_id"] for t in previous],task_ids_unchanged=True,
        endpoint_ids_and_count_unchanged=True,expected_tasks=672,expected_endpoints=672,tasks=tasks,
        no_main_Fixed_Meta_or_GENMO_changes=True,no_historical_prediction_modified=True,
        original_expected_prediction_manifest_unchanged=True)
    OUT.mkdir(parents=True,exist_ok=True)
    archive=OUT/"original_static_tasks.json"
    if archive.exists():assert extension.read(archive)==previous
    else:io.write(archive,previous)
    path=OUT/"plan.json"
    if path.exists():assert extension.read(path)==value
    else:io.write(path,value)
    print("DUOMO_STATIC_LOADER_MIGRATION",len(tasks),AUDIT_SHA,flush=True)
    return value

def bound():
    plan=extension.read(OUT/"plan.json")
    assert plan["source_sha256"]==io.sha(SOURCE)
    assert plan["original_extension_sha256"]==extension.extension_sha()
    assert plan["parent_task_plan_sha256"]==io.sha(extension.EXT/"task_plan.json")
    assert plan["initialization_audit_sha256"]==io.sha(AUDIT)==AUDIT_SHA
    return plan

def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=["prepare","infer"],required=True)
    p.add_argument("--cases",nargs="*");p.add_argument("--train-seeds",nargs="*",type=int,choices=[11,29,47])
    p.add_argument("--rank",type=int,default=0);p.add_argument("--workers",type=int,default=1)
    p.add_argument("--queue",action="store_true");p.add_argument("--preflight",action="store_true")
    p.add_argument("--limit",type=int);args=p.parse_args()
    if args.stage=="prepare":prepare();return
    plan=bound();tasks=plan["tasks"]
    if args.cases:tasks=[t for t in tasks if t["case"] in args.cases]
    if args.train_seeds:tasks=[t for t in tasks if t["config_template"]["train_seed"] in args.train_seeds]
    if args.queue:tasks=sorted(tasks,key=lambda t:io.digest([args.rank,t["task_id"]]))
    else:tasks=tasks[args.rank::args.workers]
    if args.limit:tasks=tasks[:args.limit]
    runtime=StaticRuntime("duomo");started=time.monotonic();records=[]
    try:
        while True:
            busy=0
            for task in tasks:
                case=extension.read(task["case_json"]);case["_case_path"]=task["case_json"];case["backbone"]="duomo"
                assert io.sha(task["case_json"])==task["case_sha256"]
                begin=time.monotonic()
                try:result=extension.run_once(runtime,case,task["config_template"],args.preflight)
                except BlockingIOError:busy+=1;continue
                records.append(dict(case=case["name"],seed=task["config_template"]["train_seed"],
                    status=result["status"],seconds=time.monotonic()-begin,online_labels_read=False))
                io.write(OUT/"execution"/f"rank{args.rank}_status.json",dict(complete=False,pid=__import__("os").getpid(),
                    migration_plan_sha256=io.sha(OUT/"plan.json"),latest=records[-1]))
                print("DUOMO_STATIC_LOADER",case["name"],task["config_template"]["train_seed"],result["status"],flush=True)
            if not args.queue or not busy:break
            time.sleep(30)
        io.write(OUT/"execution"/f"rank{args.rank}_costs.json",dict(complete=True,records=records,
            seconds=time.monotonic()-started,scope="Includes model/checkpoint binding, generation, conversion and IO; frontend separate; co-resident GPU timing if shared",
            migration_plan_sha256=io.sha(OUT/"plan.json")))
    finally:runtime.a.close()
if __name__=="__main__":main()
