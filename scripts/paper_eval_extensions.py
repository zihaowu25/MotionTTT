"""Versioned paper mechanism controls, state optimization, and cross-video supports.

The formal training files stay immutable. Online branches forbid label reads;
the state-calibration scorer is a separate, explicitly training-only command.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import fcntl
import gc
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve()
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
import numpy as np
import torch
import paper_eval_worker as worker
import ttt_support_infer as support
import ttt_horizon_common as io
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import AdaptationFailure, restrict_recovery_observations
import export_demo_duomo as dd
from motionttt.paths import rebase_dataset_references

def read(path):
    return rebase_dataset_references(io.read(path))

OUT = worker.OUT
EXT = OUT/"extensions"
SEEDS = (11, 29, 47)
STATE_RATES = (1e-4, 1e-3, 1e-2, 1e-1)
STATE_STEPS = 10
DUO = ROOT/"assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2"


def extension_sha():
    return io.sha(SOURCE)


@lru_cache(maxsize=1)
def training_inventory():
    from motionttt.experiments.gem import runtime as grt
    drows = {r["job"]["id"]: r for r in read(DUO/"episode_index.json")}
    entries = []
    for row in grt.rows("train"):
        ident = row["job"]["id"]
        drow = drows.get(ident)
        rp = grt.OUT/"inputs"/ident/"receipt.json"
        if drow is None or drow.get("status") != "ready" or not rp.is_file():
            continue
        rec = read(rp)
        if rec.get("status") != "ready" or rec.get("contains_labels") is not False or len(rec.get("support", [])) != 2:
            continue
        entries.append(dict(id=ident, gem_row=row, duo_row=drow, gem_receipt=str(rp),
                            gem_receipt_sha256=io.sha(rp), gem_supports=rec["support"],
                            duo_supports=drow["metadata"]["supports"]))
    return entries


def descriptors(items, bone):
    result=[]
    for item in items[:2]:
        part=item.get("selected_part") if bone=="genmo" else tuple(item.get("target_part_ids", []))
        count=item.get("target_count", item.get("available_target_points"))
        seconds=item.get("seconds", item.get("requested_seconds"))
        if part is None or count is None or seconds is None or count <= 0 or seconds <= 0:
            raise ValueError("Support descriptor lacks a reliable part/duration/target count")
        result.append(dict(part=part, target_count=int(count), seconds=float(seconds)))
    if len(result)!=2:
        raise ValueError("Cross-video control requires two complete support descriptors")
    return result


def associated(first, second):
    a,b=first["job"],second["job"]
    if a["id"]==b["id"] or a.get("source_group")==b.get("source_group"):
        return True
    a,b=a["row"],b["row"]
    for key in ["candidate_id","source_motion_id","person_group_id","recording_id","camera_group_id"]:
        if a.get(key) is not None and a.get(key)==b.get(key):
            return True
    return False


def donor_rank(receiver_descriptors, donor_descriptors, receiver_id, donor_id):
    if [r["part"] for r in receiver_descriptors] != [r["part"] for r in donor_descriptors]:
        return None
    duration=sum(abs(math.log(d["seconds"]/r["seconds"])) for r,d in zip(receiver_descriptors,donor_descriptors))
    targets=sum(abs(math.log(d["target_count"]/r["target_count"])) for r,d in zip(receiver_descriptors,donor_descriptors))
    return (duration,targets,io.digest(["paper_cross_video_v1",receiver_id,donor_id]),donor_id)


def prepare():
    """Seal choices from training metadata and reliable 2D supports, never GT values."""
    EXT.mkdir(parents=True,exist_ok=True)
    index=training_inventory()
    lookup={r["id"]:r for r in index}
    drows={r["job"]["id"]:r for r in read(DUO/"episode_index.json")}
    plan=read(OUT/"plan.json")
    path=EXT/"cross_video_plan.json"
    if not path.exists():
        selections={}
        for item in plan["cases"]:
            if item["dataset"]!="bedlam" or item["panel"]!="observed_development":
                continue
            case=read(item["path"]);receiver=drows[case["id"]]
            selections[case["name"]]={}
            for bone in ["duomo","genmo"]:
                try:
                    rs=descriptors(case["bindings"][bone]["supports"],bone)
                    candidates=[]
                    for donor in index:
                        if associated(receiver,donor["duo_row"]):
                            continue
                        ds=descriptors(donor["gem_supports" if bone=="genmo" else "duo_supports"],bone)
                        key=donor_rank(rs,ds,case["id"],donor["id"])
                        if key is not None:
                            candidates.append((key,donor,ds))
                    if not candidates:
                        raise ValueError("No unrelated train donor with the same support limb")
                    key,donor,ds=min(candidates,key=lambda r:r[0])
                    selections[case["name"]][bone]=dict(status="ready",donor_id=donor["id"],receiver_descriptors=rs,
                         donor_descriptors=ds,duration_log_distance=key[0],target_count_log_distance=key[1],
                         donor_receipt_sha256=donor["gem_receipt_sha256"] if bone=="genmo" else None,
                         donor_bank_sha256=donor["duo_row"].get("bank_sha256"),
                         donor_cache_sha256=donor["duo_row"].get("cache_sha256"),
                         donor_source=donor["duo_row"]["job"]["source_group"])
                except (ValueError,KeyError) as e:
                    selections[case["name"]][bone]=dict(status="unavailable",reason=str(e))
        io.write(path,dict(schema="paper_cross_video_selection_v1",source_sha256=extension_sha(),
            main_plan_sha256=io.sha(OUT/"plan.json"),selection="Train only; exclude associated IDs; same support limb; duration distance, target-count distance, SHA",
            labels_read_for_selection=False,selections=selections,
            donor_input_sha256={r["id"]:r["gem_receipt_sha256"] for r in index}))
    else:
        p=read(path)
        assert p["main_plan_sha256"]==io.sha(OUT/"plan.json")
        assert p["source_sha256"]==extension_sha()
    path=EXT/"state_calibration/plan.json"
    if not path.exists():
        chosen=[]
        for part in ["arm","leg"]:
            candidates=[r for r in index if r["gem_row"]["job"]["part"]==part]
            candidates.sort(key=lambda r:io.digest(["paper_state_calibration_v1",r["id"]]))
            if len(candidates)<12:
                raise ValueError("Not enough common ready training conditions for calibration")
            chosen.extend(candidates[:12])
        label_index=read(DUO/"offline_labels.json")
        cases=[]
        for i,entry in enumerate(chosen):
            r=entry["duo_row"];j=r["job"];source=j["row"]
            label=label_index[source["candidate_id"]]
            assert label["split"]=="train"
            name=f"cal{i+1:02d}_{j['part']}"
            cp=EXT/"state_calibration/cases"/f"{name}.json"
            obs=source["observations"]
            raster=entry["gem_row"]["deployment_raster"]
            case=dict(name=name,id=entry["id"],dataset="bedlam",panel="training_calibration",part=j["part"],
                source_group=j["source_group"],subject=source["person_group_id"],run_id=DUO.name,
                source_motion_id=source["source_motion_id"],recording_id=source["recording_id"],training_only=True,
                input_status=dict(duomo="ready",genmo="ready"),
                bindings=dict(observations=dict(path=obs,sha256=source["observations_sha256"]),
                    deployment_mask=dict(path=raster,sha256=io.sha(raster)),
                    labels=dict(sparse=dict(path=label["labels"],sha256=label["labels_sha256"]))))
            io.write(cp,case);cases.append(dict(name=name,id=entry["id"],path=str(cp),sha256=io.sha(cp),source_group=j["source_group"]))
        io.write(path,dict(schema="paper_state_calibration_v1",source_sha256=extension_sha(),
            main_plan_sha256=io.sha(OUT/"plan.json"),selection="SHA-selected common ready train pool; 12 arm plus12 leg",
            cases=cases,rates=list(STATE_RATES),updates=STATE_STEPS,labels_read_for_selection=False,
            criterion="Minimum source-equal training hidden595 Euclidean error; same all-rate evaluable cases; ties lower rate",
            no_development_or_test_tuning=True))
    return dict(cross_video=str(EXT/"cross_video_plan.json"),calibration=str(path))


def control_configs():
    rows=[]
    for variant in ["M00","M10","M01","M11"]:
        visible=0. if variant in ["M00","M01"] else 1.
        for seed in SEEDS:
            rows.append(dict(id=f"meta128_{variant}_s{seed}_n2",method="meta",basis_type="meta",train_seed=seed,
                control_variant=variant,training_budget=128,variant=variant,visible_weight=visible,N=2,
                milestones=[0,3],loss_mode="similarity",sampling_steps=50,
                reference_variant="visible_off" if visible==0 else "default",
                reference_group="fixed_n2_visible_off" if visible==0 else "fixed_n2_default",
                reference_K=3,extension_sha256=extension_sha()))
    return rows


def static_configs(bone):
    budget=128 if bone=="genmo" else 1024
    return [dict(id=f"static{budget}_s{seed}",method="static",basis_type="fixed",train_seed=seed,N=0,
                 training_budget=budget,variant="default",visible_weight=1. if bone=="genmo" else 0.,
                 loss_mode="similarity",sampling_steps=50,milestones=[0],reference_N=2,reference_K=3,
                 reference_variant="default",extension_sha256=extension_sha()) for seed in SEEDS]


class ExtensionRuntime(worker.Runtime):
    def checkpoint(self,cfg):
        assert cfg.get("extension_sha256")==extension_sha(),"Extension source/config mismatch"
        self.static_weight=None
        if cfg["method"]=="static":
            seed=int(cfg["train_seed"])
            if self.bone=="genmo":
                import paper_eval_controls as controls
                controls.bound();p=controls.path_for("Static",seed)/"final.pt"
                rec=read(p.with_suffix(".complete.json"))
                assert rec["complete"] and rec["updates"]==128 and rec["sha256"]==io.sha(p)
                st=torch.load(p,map_location="cpu",weights_only=False)
                assert st["binding"]==controls.binding("Static",seed) and st["updates"]==128 and st["final"]
            else:
                import paper_eval_duomo_static as controls
                controls.bound();p=controls.OUT/"training"/f"seed{seed}"/"final.pt"
                rec=read(p.parent/"receipt.json")
                assert rec["complete"] and rec["optimizer_updates"]==1024 and rec["exact_meta_accepted_order"]
                assert rec["checkpoint_sha256"]==io.sha(p)
                st=torch.load(p,map_location="cpu",weights_only=False)
                assert st["binding"]==controls.binding(seed) and st["final"]
            assert st["static"] is not None and torch.isfinite(st["static"]).all()
            assert torch.equal(st["basis"].cpu(),self.a0.cpu()),"Static must use the original A0"
            self.a.basis=self.a0.detach();self.static_weight=st["static"].to(self.device).detach()
            assert self.static_weight.shape==self.a0.shape
            return dict(path=str(p),sha256=io.sha(p),type="static",updates=cfg["training_budget"])
        if self.bone=="genmo" and cfg.get("training_budget")==128:
            import paper_eval_controls as controls
            pplan=controls.bound();variant=cfg["control_variant"];seed=int(cfg["train_seed"])
            if variant=="M11":
                p=Path(pplan["M11"][str(seed)]["path"]);rec=read(p.with_suffix(".complete.json"))
                assert io.sha(p)==pplan["M11"][str(seed)]["sha256"]==rec["sha256"]
                st=torch.load(p,map_location="cpu",weights_only=False)
                assert st["binding"]==self.formal.binding(seed) and st["updates"]==st["cursor"]==128
            else:
                p=controls.path_for(variant,seed)/"final.pt";rec=read(p.with_suffix(".complete.json"))
                assert rec["complete"] and rec["updates"]==128 and rec["sha256"]==io.sha(p)
                st=torch.load(p,map_location="cpu",weights_only=False)
                assert st["binding"]==controls.binding(variant,seed) and st["updates"]==128 and st["final"]
            assert tuple(st["basis"].shape)==(1024,96) and torch.isfinite(st["basis"]).all()
            self.a.basis=st["basis"].to(self.device).detach()
            return dict(path=str(p),sha256=io.sha(p),type="meta",updates=128,variant=variant,controls_plan_sha256=io.sha(controls.OUT/"plan.json"))
        return super().checkpoint(cfg)

    def training_bundle(self,case,cfg):
        if self.bone=="duomo":
            return super().bundle(case,cfg)
        from motionttt.experiments.gem import runtime as rt
        entry=next(r for r in training_inventory() if r["id"]==case["id"])
        ep,rec=rt.load_episode(entry["gem_row"])
        if ep is None:
            raise ValueError("Training input unavailable")
        ep=restrict_recovery_observations(ep)
        assert ep["contains_labels"] is False
        b=support.Bundle.__new__(support.Bundle)
        b.a=self.a;b.bone=self.bone;b.case=case;b.device=self.device
        b.config=copy.deepcopy(self.cfg);b.config["loss_mode"]=cfg["loss_mode"];b.n=cfg["N"]
        b.ep=ep;b.available=len(ep["supports"]);b.ep=b.prefix(b.n)
        self.a.visible_weight=float(cfg.get("visible_weight",1.))
        b.formal=self.formal;b.frozen=self.frozen
        b.input_binding=dict(original_receipt_sha256=entry["gem_receipt_sha256"],episode_sha256=rec["episode_sha256"],
                             final_role_sha256=support.tree_sha(ep["final"]),split="train")
        b.selected=list(range(min(b.n,b.available)));b.failure=None if b.available>=b.n else "Insufficient train supports"
        b.basis_sha=support.tree_sha(self.a.basis);b.basis_version=self.a.basis._version
        return b

    def bundle(self,case,cfg):
        b=self.training_bundle(case,cfg) if cfg.get("input_split")=="train" else super().bundle(case,cfg)
        if cfg.get("variant")!="cross_video":
            return b
        path=EXT/"cross_video_plan.json";p=read(path)
        assert p["source_sha256"]==extension_sha() and io.sha(path)==cfg["donor_plan_sha256"]
        choice=p["selections"][case["name"]][self.bone]
        b.input_binding["cross_video_selection"]=choice
        b.input_binding["cross_video_plan_sha256"]=io.sha(path)
        if choice["status"]!="ready":
            b.available=0;b.selected=[];b.failure=choice["reason"]
            return b
        entry=next(r for r in training_inventory() if r["id"]==choice["donor_id"])
        j=entry["duo_row"]["job"]
        donor_case=dict(name="donor_"+io.digest(choice["donor_id"])[:16],id=choice["donor_id"],dataset="bedlam",
                        source_group=j["source_group"],part=j["part"],panel="training_donor",run_id=DUO.name)
        donor_cfg=dict(cfg,input_split="train",variant="donor")
        donor=self.training_bundle(donor_case,donor_cfg)
        if self.bone=="genmo":assert donor.input_binding["original_receipt_sha256"]==choice["donor_receipt_sha256"]
        b.donor_bundle=donor
        b.chunk_losses=lambda weight,indices:donor.chunk_losses(weight,indices)
        b.original_loss=lambda weight,n:donor.original_loss(weight,n)
        b.available=donor.available;b.selected=donor.selected;b.failure=donor.failure
        b.input_binding["donor_input_binding"]=donor.input_binding
        return b

    def run(self,case,cfg,preflight=False):
        assert cfg.get("extension_sha256")==extension_sha()
        return super().run(case,cfg,preflight)



def decode_gem_state(adapter, role, state, full=False):
    """Decode GENMO's native x0 with its original body/camera conventions."""
    decoded=adapter.model.pipeline.endecoder.decode(state)
    betas,pose,orient=[decoded[k][0] for k in ("betas","body_pose","global_orient")]
    root_camera=role["root_camera"].cuda()
    rest=adapter.lite.get_skeleton(decoded["betas"])[0,:,0]
    parameters=dict(betas=betas,body_pose=pose,global_orient=orient,transl=root_camera-rest)
    _,joints=adapter.lite(**parameters)
    homogeneous=torch.einsum("tij,tnj->tni",role["K"].cuda(),joints)
    transform=role["T_camera_from_world"].cuda()
    def world(points):
        return torch.einsum("tnc,tcd->tnd",points-transform[:,None,:3,3],transform[:,:3,:3])
    root=world(root_camera[:,None])[:,0]
    result=dict(uv=homogeneous[...,:2]/homogeneous[...,2:],depth=joints[...,2],
                root_world=root,joints_world=world(joints),parameters=parameters)
    if full:
        result["vertices_world"]=world(adapter.full_body(**parameters).vertices)
        result["centered_mesh"]=result["vertices_world"]-root[:,None]
    return result


def sample_state(runtime,bundle):
    with support.preserve_rng(),torch.no_grad():
        if runtime.bone=="duomo":
            state=runtime.a.sample(bundle.cache["final"]["batch"],None).detach()
        else:
            state=runtime.a.sample(bundle.ep["final"],None,differentiable=False)["pred_x"].detach()
    if not torch.isfinite(state).all():
        raise AdaptationFailure("Nonfinite frozen motion state")
    return state


def decode_state(runtime,bundle,state,full=False):
    if runtime.bone=="duomo":
        from motionttt.ttt.sampling import decode_fixed_root
        return decode_fixed_root(runtime.a,bundle.cache["final"],state)
    return decode_gem_state(runtime.a,bundle.ep["final"],state,full)


def state_loss(runtime,bundle,prediction):
    """Deployment-only observations; no support targets or 3D labels."""
    if runtime.bone=="duomo":
        from motionttt.ttt.geometry import recovery_residual
        return recovery_residual(prediction,bundle.ep.targets,torch.zeros_like(bundle.ep.O),bundle.ep.O,"full2d")
    from motionttt.ttt.objectives import aligned_recovery
    observed=bundle.ep["reliable_visible"].cuda()
    if not observed.any():
        raise AdaptationFailure("No reliable deployment observations")
    if (prediction["depth"][observed]<=.01).any():
        raise AdaptationFailure("A reliable deployment joint has nonpositive predicted depth")
    loss,details=aligned_recovery(prediction["uv"],bundle.ep["target_uv"].cuda(),
        bundle.ep["target_confidence"].cuda(),torch.zeros_like(observed),observed,
        bundle.ep["image_size"].cuda(),"full2d")
    if not torch.isfinite(loss):
        raise AdaptationFailure("Nonfinite deployment recovery objective")
    return loss,details


def updated_state(initial,variable,bone):
    return torch.cat([variable,initial[...,-3:]],dim=-1) if bone=="duomo" else variable


def optimize_state(runtime,bundle,initial,lr,resume=None,save=None):
    """Ten native-state SGD steps, holding every backbone/fast weight fixed."""
    state=initial[...,:-3] if runtime.bone=="duomo" else initial
    variable=state.clone().detach().requires_grad_(True)
    cursor=0;trace=[];failure=None
    if resume is not None:
        assert torch.equal(resume["initial"],initial.cpu()),"Frozen initial state changed on resume"
        variable=resume["variable"].to(runtime.device).detach().requires_grad_(True)
        cursor=int(resume["cursor"]);trace=resume["trace"];failure=resume["failure"]
        io.restore_rng(resume["rng"])
    zero_root=decode_state(runtime,bundle,initial,False)
    zero_root=zero_root.root_world.detach() if runtime.bone=="duomo" else zero_root["root_world"].detach()
    for k in range(cursor,STATE_STEPS):
        if failure is None:
            try:
                prediction=decode_state(runtime,bundle,updated_state(initial,variable,runtime.bone),False)
                loss,details=state_loss(runtime,bundle,prediction)
                gradient=torch.autograd.grad(loss,variable)[0]
                if not torch.isfinite(gradient).all():
                    raise AdaptationFailure("Nonfinite native-state gradient")
                new=(variable-float(lr)*gradient).detach()
                if not torch.isfinite(new).all():
                    raise AdaptationFailure("Nonfinite native-state update")
                trace.append(dict(step=k+1,loss_state=k,loss=float(loss.detach()),
                    gradient_norm=float(gradient.norm()),successful_update=True,details=details))
                variable=new.requires_grad_(True)
                del prediction,loss,gradient,new
            except (ValueError,AdaptationFailure,FloatingPointError,torch.cuda.OutOfMemoryError) as e:
                failure=type(e).__name__+": "+str(e);gc.collect();torch.cuda.empty_cache()
        cursor=k+1
        if save:
            save(dict(initial=initial.cpu(),variable=variable.detach().cpu(),cursor=cursor,
                      trace=trace,failure=failure,rng=io.rng_state()))
    final=initial if failure else updated_state(initial,variable,runtime.bone)
    prediction=decode_state(runtime,bundle,final,True)
    root=prediction.root_world.detach() if runtime.bone=="duomo" else prediction["root_world"].detach()
    if not torch.equal(root,zero_root):
        raise ValueError("State optimization changed frozen root")
    coords=prediction.mesh_world if runtime.bone=="duomo" else prediction["vertices_world"]
    if not torch.isfinite(coords).all():
        failure="Nonfinite final decoded motion"
        prediction=decode_state(runtime,bundle,initial,True)
    final_loss=None
    if failure is None:
        try:
            l,_=state_loss(runtime,bundle,prediction);final_loss=float(l.detach());del l
        except (ValueError,AdaptationFailure) as e:
            failure=type(e).__name__+": "+str(e)
            prediction=decode_state(runtime,bundle,initial,True)
    return prediction,dict(trace=trace,failure=failure,actual_updates=sum(int(x["successful_update"]) for x in trace),
        final_deployment_loss=final_loss,state_change_rms=float((variable.detach()-state).square().mean().sqrt()))


def export_decoded(runtime,bundle,prediction,out,step,sparse_only=False):
    """Export generated state through the same native body conversion."""
    path=out/f"k{step:02d}.npz"
    if runtime.bone=="duomo":
        if sparse_only:
            worker.npz(path,sparse_world=prediction.mesh_world.detach().cpu().numpy(),
                root_world=prediction.root_world.detach().cpu().numpy(),
                frame_ids=bundle.ep.targets.frame_ids.cpu().numpy(),
                timestamps=bundle.ep.targets.timestamps.cpu().numpy())
        else:
            runtime.demo.generate_mesh(runtime.exporter,prediction,bundle.ep.targets,out,step)
    else:
        vals={k:prediction[k].detach().cpu().numpy() for k in ["vertices_world","root_world","joints_world"]}
        vals.update(frame_ids=bundle.ep["frame_ids"].numpy(),timestamps=bundle.ep["timestamps"].numpy(),
            K=bundle.ep["final"]["K"].numpy(),
            T_camera_from_world=bundle.ep["final"]["T_camera_from_world"].numpy())
        if not sparse_only:
            vals["faces"]=np.asarray(runtime.a.faces)
            for key,value in prediction["parameters"].items():
                vals["parameter_"+key]=value.detach().cpu().numpy()
        if not all(np.isfinite(x).all() for x in vals.values() if np.issubdtype(x.dtype,np.number)):
            raise AdaptationFailure("Nonfinite exported native state")
        worker.npz(path,**vals)
    return path


def once_binding(runtime,case,cfg,checkpoint):
    return dict(schema="paper_extension_inference_v1",case_sha256=io.sha(case["_case_path"]),
        case_id=case["id"],case=case["name"],backbone=runtime.bone,config=cfg,checkpoint=checkpoint,
        protocol_sha256=io.sha(OUT/"protocol.json"),source_files=runtime.sources,
        extension_sha256=extension_sha(),basis_sha256=support.tree_sha(runtime.a.basis),
        online_labels_allowed=False)


def run_once(runtime,case,cfg,preflight=False):
    """No-support Static/State output, sealed identically to the main worker."""
    assert cfg["method"] in ["static","state_optimization"] and cfg["N"]==0
    assert cfg["reference_N"]==2 and cfg["reference_K"]==3
    assert cfg["extension_sha256"]==extension_sha()
    top=OUT/("preflight/extensions" if preflight else "predictions")
    out=top/runtime.bone/cfg["id"]/case["name"];out.mkdir(parents=True,exist_ok=True)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
        checkpoint=runtime.checkpoint(cfg);runtime.set_steps(50)
        binding=once_binding(runtime,case,cfg,checkpoint)
        bp=out/"binding.json"
        if bp.exists():assert read(bp)==binding,"Extension resume binding differs"
        else:io.write(bp,binding)
        receipt_path=out/"online_receipt.json"
        if receipt_path.exists():
            done=read(receipt_path);assert done["binding_sha256"]==io.digest(binding)
            for pred in done.get("predictions",{}).values():
                assert io.sha(pred["path"])==pred["prediction_sha256"]
            return done
        if case.get("input_status",{}).get(runtime.bone) in ["input_failure","frontend_unavailable"]:
            result=dict(complete=True,status="input_unavailable",failure=case["input_status"][runtime.bone],
                predictions={},binding_sha256=io.digest(binding),config=cfg,case=case["name"],backbone=runtime.bone,
                labels_read_online=False)
            io.write(receipt_path,result);return result
        try:
            with forbid_labels(),dd.no_labels():bundle=runtime.bundle(case,cfg)
        except (ValueError,FileNotFoundError,KeyError) as e:
            result=dict(complete=True,status="input_unavailable",failure=str(e),predictions={},
                binding_sha256=io.digest(binding),config=cfg,case=case["name"],backbone=runtime.bone,labels_read_online=False)
            io.write(receipt_path,result);return result
        failure=None;trace=[];details={};published={}
        with forbid_labels(),dd.no_labels():
            # Frozen remains a separate artifact; it cannot overwrite Static k00.
            frozen=out/"frozen_reference";frozen.mkdir(exist_ok=True)
            with support.preserve_rng():root,_=runtime.export(bundle,None,0,frozen,binding)
            with np.load(frozen/"k00.npz",allow_pickle=False) as z:
                root=z["root_world"].copy()
                zero_sparse=z["sparse_world"].copy() if runtime.bone=="duomo" else None
                zero_full=z["vertices_world"].copy()
            if cfg["method"]=="static":
                try:
                    with support.preserve_rng():
                        runtime.export(bundle,runtime.static_weight,0,out,binding,root)
                except (ValueError,AdaptationFailure,FloatingPointError,torch.cuda.OutOfMemoryError) as e:
                    failure=type(e).__name__+": "+str(e)
                    support.share_npz(frozen/"k00.npz",out/"k00.npz",io.sha(frozen/"k00.npz"))
                steps=[0]
            else:
                support.share_npz(frozen/"k00.npz",out/"k00.npz",io.sha(frozen/"k00.npz"))
                state=sample_state(runtime,bundle)
                with torch.no_grad():zero=decode_state(runtime,bundle,state,True)
                zero_root=zero.root_world.cpu().numpy() if runtime.bone=="duomo" else zero["root_world"].cpu().numpy()
                zero_coord=zero.mesh_world.cpu().numpy() if runtime.bone=="duomo" else zero["vertices_world"].cpu().numpy()
                assert np.array_equal(root,zero_root),"State zero root differs from Frozen"
                difference=float(np.abs(zero_coord-(zero_sparse if runtime.bone=="duomo" else zero_full)).max())
                assert difference<=1e-5,("Native state zero output differs from Frozen",difference)
                io.write(out/"native_state_preflight.json",dict(passed=True,zero_vertices_max_abs_m=difference,
                    root_exact=True,W_zero=True,labels_read_online=False,source_sha256=extension_sha()))
                latest=out/"latest.pt";resume=None
                if latest.exists():
                    resume=torch.load(latest,map_location="cpu",weights_only=False)
                    assert resume.pop("binding_sha256")==io.digest(binding)
                def save(value):
                    value=dict(value,binding_sha256=io.digest(binding))
                    temp=latest.with_suffix(".partial");torch.save(value,temp);temp.replace(latest)
                pred,details=optimize_state(runtime,bundle,state,cfg["state_lr"],resume,save)
                failure=details["failure"];trace=details["trace"]
                if failure:
                    support.share_npz(out/"k00.npz",out/"k10.npz",io.sha(out/"k00.npz"))
                else:export_decoded(runtime,bundle,pred,out,STATE_STEPS)
                steps=[0,STATE_STEPS]
            for step in steps:
                path=out/f"k{step:02d}.npz"
                with np.load(path,allow_pickle=False) as z:
                    assert np.array_equal(root,z["root_world"]),"Export changed frozen root"
                static=cfg["method"]=="static"
                actual=0 if static or step==0 else details["actual_updates"]
                published_state=("static" if failure is None else 0) if static else (0 if failure or step==0 else STATE_STEPS)
                rec=dict(complete=True,status="fallback" if failure and (static or step) else "ready",
                    fallback_reason=failure if static or step else None,prediction_sha256=io.sha(path),
                    binding_sha256=io.digest(binding),labels_read_online=False,root_exact=True,
                    case=case["name"],id=case["id"],panel=case["panel"],backbone=runtime.bone,
                    configuration_id=cfg["id"],method=cfg["method"],basis_type=cfg["basis_type"],
                    train_seed=cfg.get("train_seed"),N=0,K=step,step=step,visible_weight=cfg["visible_weight"],
                    variant=cfg["variant"],training_budget=cfg["training_budget"],reference_N=2,reference_K=3,
                    reference_variant="default",reference_group="fixed_n2_default",sampling_steps=50,
                    actual_updates=actual,published_weight_state=published_state,support_available=None,
                    support_loss=None,loss_state=None,checkpoint=checkpoint,input_binding=bundle.input_binding,
                    source_files=runtime.sources,extension_sha256=extension_sha(),
                    state_lr=cfg.get("state_lr"),deployment_loss=details.get("final_deployment_loss") if step else None,
                    seconds=time.monotonic()-begin)
                io.write(path.with_suffix(".json"),rec);published[str(step)]=dict(rec,path=str(path))
            runtime.frozen_check();bundle.check_frozen()
        result=dict(complete=True,status="fallback" if failure else "ready",failure=failure,predictions=published,
            binding_sha256=io.digest(binding),config=cfg,case=case["name"],backbone=runtime.bone,trace=trace,
            labels_read_online=False,frozen_unchanged=True,root_exact=True,seconds=time.monotonic()-begin,
            peak_memory_GiB=torch.cuda.max_memory_allocated()/2**30)
        io.write(receipt_path,result)
        return result


def state_configs(bone):
    path=EXT/"state_calibration"/bone/"locked_config.json"
    locked=read(path)
    assert locked["complete"] and locked["training_only"] and locked["no_development_or_test_tuning"]
    assert locked["extension_sha256"]==extension_sha()
    assert locked["calibration_plan_sha256"]==io.sha(EXT/"state_calibration/plan.json")
    return [dict(id="state10_locked",method="state_optimization",basis_type="fixed",train_seed=None,N=0,
        training_budget=0,variant="default",visible_weight=1. if bone=="genmo" else 0.,
        loss_mode="full2d",sampling_steps=50,milestones=[0,10],reference_N=2,reference_K=3,
        reference_variant="default",state_lr=locked["selected_lr"],
        state_calibration_sha256=io.sha(path),extension_sha256=extension_sha())]


def cross_configs(bone):
    path=EXT/"cross_video_plan.json"
    plan=read(path)
    assert plan["source_sha256"]==extension_sha()
    return [dict(id="cross_video_fixed_n2",method="fixed",basis_type="fixed",train_seed=None,N=2,
        training_budget=0,variant="cross_video",visible_weight=1. if bone=="genmo" else 0.,
        loss_mode="similarity",sampling_steps=50,milestones=[0,3],reference_K=3,
        reference_variant="default",donor_plan_sha256=io.sha(path),extension_sha256=extension_sha())]


def calibrate(runtime,case,plan_sha):
    """Generate all candidate learning-rate outputs with labels disabled."""
    assert case["training_only"] and case["panel"]=="training_calibration"
    out=EXT/"state_calibration"/runtime.bone/"predictions"/case["name"]
    out.mkdir(parents=True,exist_ok=True)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=dict(id="state_calibration",method="state_optimization",basis_type="fixed",train_seed=None,N=0,
            training_budget=0,variant="default",visible_weight=1. if runtime.bone=="genmo" else 0.,
            loss_mode="full2d",sampling_steps=50,input_split="train",extension_sha256=extension_sha())
        checkpoint=runtime.checkpoint(cfg);binding=once_binding(runtime,case,cfg,checkpoint)
        binding["calibration_plan_sha256"]=plan_sha
        bp=out/"binding.json"
        if bp.exists():assert read(bp)==binding,"Calibration resume source/config differs"
        else:io.write(bp,binding)
        done=out/"receipt.json"
        if done.exists():
            rec=read(done);assert rec["binding_sha256"]==io.digest(binding)
            for p in rec["predictions"].values():assert io.sha(p["path"])==p["sha256"]
            return rec
        with forbid_labels(),dd.no_labels():
            bundle=runtime.bundle(case,cfg)
            initial=sample_state(runtime,bundle)
            with torch.no_grad():frozen=decode_state(runtime,bundle,initial,True)
            p=export_decoded(runtime,bundle,frozen,out,0,sparse_only=True)
            reference_root=frozen.root_world.detach() if runtime.bone=="duomo" else frozen["root_world"].detach()
            outputs={"frozen":dict(path=str(p),sha256=io.sha(p),status="ready",actual_updates=0)}
            for lr in STATE_RATES:
                key=format(lr,".0e");folder=out/key;folder.mkdir(exist_ok=True)
                rp=folder/"receipt.json"
                if rp.exists():
                    previous=read(rp);assert previous["binding_sha256"]==io.digest(binding) and previous["lr"]==lr
                    assert io.sha(previous["path"])==previous["sha256"]
                    outputs[key]=previous;continue
                latest=folder/"latest.pt";resume=None
                if latest.exists():
                    resume=torch.load(latest,map_location="cpu",weights_only=False)
                    assert resume.pop("binding_sha256")==io.digest(binding) and resume.pop("lr")==lr
                def save(value):
                    temp=latest.with_suffix(".partial")
                    torch.save(dict(value,binding_sha256=io.digest(binding),lr=lr),temp);temp.replace(latest)
                prediction,details=optimize_state(runtime,bundle,initial,lr,resume,save)
                root=prediction.root_world.detach() if runtime.bone=="duomo" else prediction["root_world"].detach()
                assert torch.equal(root,reference_root)
                path=export_decoded(runtime,bundle,prediction,folder,10,sparse_only=True)
                rec=dict(complete=True,lr=lr,path=str(path),sha256=io.sha(path),
                    binding_sha256=io.digest(binding),labels_read_online=False,root_exact=True,
                    status="fallback" if details["failure"] else "ready",**details)
                io.write(rp,rec);outputs[key]=rec
            runtime.frozen_check();bundle.check_frozen()
        rec=dict(complete=True,binding_sha256=io.digest(binding),predictions=outputs,
                 source_sha256=extension_sha(),training_only=True,labels_read_online=False,root_exact=True)
        io.write(done,rec);return rec


def calibration_score(bone):
    """Separate post-seal process; 3D labels can only score train calibration."""
    from motionttt.evaluation import paper_protocol as metrics
    from motionttt.observations.raster_occlusion import load_mask
    path=EXT/"state_calibration/plan.json";plan=read(path)
    assert plan["source_sha256"]==extension_sha() and plan["no_development_or_test_tuning"]
    mapping,reg,_,geometry=metrics.body_geometry()
    sparse_root=reg[12].toarray().reshape(-1)
    records=[];by_case={}
    for item in plan["cases"]:
        assert io.sha(item["path"])==item["sha256"]
        case=read(item["path"])
        assert case["training_only"] and case["panel"]=="training_calibration"
        folder=EXT/"state_calibration"/bone/"predictions"/case["name"]
        rec=read(folder/"receipt.json")
        assert rec["complete"] and rec["training_only"] and rec["labels_read_online"] is False
        assert rec["source_sha256"]==extension_sha()
        bind=read(folder/"binding.json")
        assert bind["calibration_plan_sha256"]==io.sha(path) and rec["binding_sha256"]==io.digest(bind)
        observations=metrics.bound(case["bindings"]["observations"])
        labels=metrics.bound(case["bindings"]["labels"]["sparse"])
        mb=case["bindings"]["deployment_mask"]
        assert io.sha(mb["path"])==mb["sha256"];mask=load_mask(mb["path"])
        gt=np.asarray(labels["mesh_world"],dtype=np.float64)
        assert gt.ndim==3 and gt.shape[1:]==(595,3)
        gt_valid=np.asarray(labels["label_valid"],dtype=bool)&np.asarray(observations["frame_valid"],bool)[:,None]
        gt_valid &= np.isfinite(gt).all(-1)
        _,legal,covered=metrics.project_gt(gt,observations["K"],observations["T_camera_from_world"],
                                          observations["image_size"],mask)
        hidden=gt_valid&legal&covered
        gt=gt-np.einsum("v,tvc->tc",sparse_root,gt)[:,None]
        condition={}
        for key,entry in rec["predictions"].items():
            assert io.sha(entry["path"])==entry["sha256"]
            with np.load(entry["path"],allow_pickle=False) as z:
                for field in ["frame_ids","timestamps"]:
                    assert np.array_equal(z[field],observations[field]),"Calibration frame/time identity mismatch"
                coords=np.asarray(z["sparse_world"] if bone=="duomo" else metrics.map_points(z["vertices_world"],mapping),np.float64)
            coords=coords-np.einsum("v,tvc->tc",sparse_root,coords)[:,None]
            errors=np.linalg.norm(coords-gt,axis=-1)*1000
            if hidden.any() and not np.isfinite(errors[hidden]).all():
                raise ValueError("Invalid calibration prediction cannot be deleted from scoring")
            value=float(errors[hidden].mean()) if hidden.any() else None
            row=dict(case=case["name"],id=case["id"],source_group=case["source_group"],rate=key,
                hidden595_PVE_mm=value,hidden_points=int(hidden.sum()),status=entry["status"],
                prediction_sha256=entry["sha256"])
            records.append(row);condition[key]=row
        by_case[case["name"]]=condition
    required=["frozen"]+[format(x,".0e") for x in STATE_RATES]
    common=[name for name,q in by_case.items() if set(q)==set(required) and
            all(q[k]["hidden595_PVE_mm"] is not None for k in required)]
    if not common:raise ValueError("No common evaluable training calibration conditions")
    scores={}
    for key in required:
        groups={}
        for name in common:
            row=by_case[name][key]
            groups.setdefault(row["source_group"],[]).append(row["hidden595_PVE_mm"])
        scores[key]=dict(source_equal_H595_mm=float(np.mean([np.mean(v) for v in groups.values()])),
                        sources=len(groups),conditions=len(common))
    selected=min(STATE_RATES,key=lambda lr:(scores[format(lr,".0e")]["source_equal_H595_mm"],lr))
    directory=EXT/"state_calibration"/bone
    raw=directory/"scores.json"
    metrics.write(raw,dict(records=records,scores=scores,common_conditions=common,
                           total_conditions=len(plan["cases"]),geometry=geometry))
    result=dict(complete=True,training_only=True,no_development_or_test_tuning=True,backbone=bone,
        selected_lr=selected,updates=STATE_STEPS,calibration_plan_sha256=io.sha(path),
        scores_sha256=io.sha(raw),extension_sha256=extension_sha(),criterion=plan["criterion"],
        scores=scores,common_evaluable_conditions=len(common),total_conditions=len(plan["cases"]))
    lockpath=directory/"locked_config.json"
    if lockpath.exists():assert read(lockpath)==result,"Locked calibration cannot be tuned after release"
    else:io.write(lockpath,result)
    print("STATE_CALIBRATION_LOCKED",bone,selected,scores,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",required=True,choices=["prepare","control-infer","static","state","cross-video","state-calibrate","calibration-score"])
    parser.add_argument("--backbone",choices=["duomo","genmo"])
    parser.add_argument("--plan",type=Path,default=OUT/"plan.json")
    parser.add_argument("--cases",nargs="*");parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1);parser.add_argument("--queue",action="store_true")
    parser.add_argument("--limit",type=int);parser.add_argument("--config-limit",type=int)
    parser.add_argument("--train-seeds",type=int,nargs="*",choices=list(SEEDS))
    parser.add_argument("--variants",nargs="*",choices=["M00","M10","M01","M11"])
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    if not 0<=args.rank<args.workers:parser.error("Invalid rank/workers")
    if args.stage=="prepare":
        print(json.dumps(prepare(),indent=2));return
    if not args.backbone:parser.error("--backbone is required for this stage")
    if args.stage=="calibration-score":
        calibration_score(args.backbone);return
    if args.stage=="control-infer" and args.backbone!="genmo":
        parser.error("The 128-step factorial is GENMO-only")
    plan=read(EXT/"state_calibration/plan.json" if args.stage=="state-calibrate" else args.plan)
    records=plan["cases"]
    if args.stage!="state-calibrate":
        records=[r for r in records if r["dataset"]=="bedlam" and r["panel"]=="observed_development"]
    if args.cases:records=[r for r in records if r["name"] in args.cases]
    if args.queue:records=sorted(records,key=lambda r:io.digest([args.rank,r["name"]]))
    else:records=records[args.rank::args.workers]
    if args.limit:records=records[:args.limit]
    runtime=ExtensionRuntime(args.backbone)
    try:
        while True:
            busy=0
            for record in records:
                case=read(record["path"]);case["backbone"]=args.backbone;case["_case_path"]=record["path"]
                if args.stage=="state-calibrate":
                    try:
                        result=calibrate(runtime,case,io.sha(EXT/"state_calibration/plan.json"))
                        print("EXTENSION_CALIBRATION",args.backbone,case["name"],result["complete"],flush=True)
                    except BlockingIOError:busy+=1
                    continue
                configs=(control_configs() if args.stage=="control-infer" else
                         static_configs(args.backbone) if args.stage=="static" else
                         state_configs(args.backbone) if args.stage=="state" else cross_configs(args.backbone))
                if args.train_seeds:configs=[c for c in configs if c.get("train_seed") in args.train_seeds]
                if args.variants:configs=[c for c in configs if c.get("control_variant") in args.variants]
                if args.config_limit:configs=configs[:args.config_limit]
                for cfg in configs:
                    try:
                        result=(run_once(runtime,case,cfg,args.preflight) if args.stage in ["static","state"]
                                else runtime.run(case,cfg,args.preflight))
                        print("PAPER_EXTENSION",args.backbone,case["name"],cfg["id"],result["status"],flush=True)
                    except BlockingIOError:busy+=1
            if not args.queue or not busy:break
            print("PAPER_EXTENSION_BUSY",busy,flush=True)
            time.sleep(30)
    finally:runtime.a.close()

if __name__=="__main__":main()
