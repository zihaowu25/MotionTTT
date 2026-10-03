"""Real RGB + frozen released motion sampling + one independent fast update.

The slow adapter is random, cameras are explicitly uncalibrated debug assumptions,
no labels are read, and no metric here establishes reconstruction quality.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from motionttt.runtime import select_device,sha256_file
from motionttt.contracts import MotionPrediction
from motionttt.backbones.external_rgb_extractor import factory
from motionttt.backbones.external_mesh_provider import ExternalMeshProvider
from motionttt.observations.extraction import MaskedRGBExtractor
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.data.episodes import EpisodeConfig,build_episode
from motionttt.models.motion_refiner import AdapterConfig,MotionRefiner
from motionttt.inference.adaptation import AdaptationConfig,adapt_episode,static_prediction
from motionttt.inference.output import save_prediction
from motionttt.losses.observation_recovery import RecoveryLossConfig


class TimedExtractor(MaskedRGBExtractor):
    def __init__(self,original,rows):
        self.__dict__.update(original.__dict__)
        self.timing_rows=rows
    def extract(self,*args,**kwargs):
        torch.cuda.synchronize();started=time.perf_counter()
        result=super().extract(*args,**kwargs)
        torch.cuda.synchronize()
        self.timing_rows.append({"kind":"masked_rgb_reextract","seconds":time.perf_counter()-started,
                                 "reliable_points":int(result.reliable_visible.sum()),
                                 "reliable_per_frame":result.reliable_visible.sum(-1).tolist()})
        return result


class TimedProvider:
    def __init__(self,original,rows):self.original=original;self.rows=rows
    def fingerprint(self):return self.original.fingerprint()
    def reconstruct(self,context,seed=0):
        torch.cuda.synchronize();started=time.perf_counter()
        result=self.original.reconstruct(context,seed=seed)
        torch.cuda.synchronize()
        self.rows.append({"kind":"frozen_motion_sampling","seconds":time.perf_counter()-started,
                          "steps":self.original.steps,"seed":seed,"allowed_points":int(context.allowed.sum()),
                          "actual_positive_confidence_points":int((context.allowed & (context.confidence>0)).sum())})
        return result


def frozen_prediction(task):
    p=task.proposal;mesh=p.mesh_world();joints=None
    if task.context.joint_regressor is not None:
        joints=torch.einsum("jn,tnc->tjc",task.context.joint_regressor.to(mesh),mesh)
    return MotionPrediction(p.centered_mesh,p.root_step,p.root_world(),mesh,joints)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/experiments/rgb_integration_debug.json")
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
    if not cfg.get("diagnostic_only") or cfg.get("training") is not False:
        raise ValueError("This runner is restricted to label-free diagnostic inference")
    report={"config":str(Path(args.config).resolve()),"config_sha256":sha256_file(args.config),
            "diagnostic_only":True,"trained_adapter":False,"labels_loaded":False,
            "method_benefit_evidence":False,"success":False,"timings":{},"events":[]}
    output=Path(cfg["output_root"]);output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        device=select_device("cuda");torch.cuda.reset_peak_memory_stats()
        report["gpu"]=torch.cuda.get_device_name();report["cuda_visible_count"]=torch.cuda.device_count()
        torch.manual_seed(int(cfg["seed"]))
        obs=load_observation_bundle(cfg["observations"])
        if (obs.metadata or {}).get("diagnostic_only") is not True or (obs.metadata or {}).get("training_eligible") is not False:
            raise ValueError("Expected explicitly diagnostic real-RGB observation provenance")
        report["observations_sha256"]=sha256_file(cfg["observations"])
        report["camera_source"]=obs.metadata["camera_source"]
        frontend_cfg=json.loads(Path(cfg["frontend_config"]).read_text())
        stage=time.perf_counter();frontend=factory(frontend_cfg)
        frontend.plugin._load_models();torch.cuda.synchronize()
        report["timings"]["rgb_model_load_seconds"]=time.perf_counter()-stage
        extractor=TimedExtractor(frontend.masked_extractor,report["events"])
        stage=time.perf_counter();core=ExternalMeshProvider(**cfg["provider"]);torch.cuda.synchronize()
        report["timings"]["motion_model_load_seconds"]=time.perf_counter()-stage
        report["provider"]=core.fingerprint()
        report["provider_input_gates"]=[]
        original_reconstruct=core.model.reconstruct_motion
        def capture_input_gates(batch,*args,**kwargs):
            # Inspect the actual tensor boundary, never change upstream data or
            # implementation. This owned instance is discarded at process exit.
            valid=batch["valid_frame"].detach().cpu().bool()[0]
            dense=batch["lo6d_mesh2d"].detach().cpu()[0]
            report["provider_input_gates"].append({
                "call_index":len(report["provider_input_gates"]),
                "valid_frame":valid.tolist(),
                "positive_dense_confidence_per_frame":(dense[:,:,-1]>0).sum(-1).tolist()})
            return original_reconstruct(batch,*args,**kwargs)
        core.model.reconstruct_motion=capture_input_gates
        provider=TimedProvider(core,report["events"])
        model=MotionRefiner(AdapterConfig(**cfg["model"])).to(device)
        state_before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        w0_before={k:v.detach().cpu().clone() for k,v in model.initial_fast_weights(detach=True).items()}
        stage=time.perf_counter()
        episode=build_episode(obs,provider,EpisodeConfig(**cfg["episode"]),labels=None,
                              cache=None,seed=int(cfg["seed"]),extractor=extractor).to(device)
        torch.cuda.synchronize();report["timings"]["task_bank_seconds"]=time.perf_counter()-stage
        assert episode.labels is None and len(episode.support)==1
        assert torch.equal(episode.A,episode.O & ~episode.V)
        assert not (episode.support[0].target_mask & episode.V).any()
        report["masks"]={"H":int(episode.H.sum()),"O":int(episode.O.sum()),"V":int(episode.V.sum()),
                         "M":int(episode.support[0].target_mask.sum()),
                         "V_frame_ids":obs.frame_ids[episode.V.cpu().any(-1)].tolist(),
                         "M_frame_ids":obs.frame_ids[episode.support[0].target_mask.cpu().any(-1)].tolist(),
                         "support_actual_positive_confidence":int((episode.support[0].task.context.allowed & (episode.support[0].task.context.confidence>0)).sum())}
        frozen=frozen_prediction(episode.final_task)
        stage=time.perf_counter();static=static_prediction(model,episode.final_task);torch.cuda.synchronize()
        report["timings"]["static_adapter_seconds"]=time.perf_counter()-stage
        stage=time.perf_counter()
        result=adapt_episode(episode,model,AdaptationConfig(**cfg["adaptation"]),RecoveryLossConfig(**cfg["recovery_loss"]))
        torch.cuda.synchronize();report["timings"]["fast_adaptation_seconds"]=time.perf_counter()-stage
        unchanged=all(torch.equal(state_before[k],v.detach().cpu()) for k,v in model.state_dict().items())
        w0_unchanged=all(torch.equal(w0_before[k],v.detach().cpu()) for k,v in model.initial_fast_weights(detach=True).items())
        if not unchanged or not w0_unchanged:raise AssertionError("Inference mutated slow parameters or W0")
        report["slow_parameters_bitwise_unchanged"]=unchanged;report["W0_bitwise_unchanged"]=w0_unchanged
        report["trace"]=result.trace
        report["selected_step"]=result.selected_step;report["fallback"]=result.fallback
        report["reason"]=result.reason;report["initial_check"]=result.initial_score;report["selected_check"]=result.best_score
        if len(result.trace)!=1 or "gradient_norm" not in result.trace[0]:
            raise AssertionError("Expected one real fast update; see independent check/recovery failure trace")
        grad=result.trace[0]["gradient_norm"];shift=result.trace[0]["relative_weight_distance"]
        if not math.isfinite(grad) or grad<=0 or not math.isfinite(shift) or shift<=0:
            raise AssertionError("Fast update must have finite nonzero gradient and weight shift")
        report["one_finite_nonzero_fast_update"]=True
        if len(report["provider_input_gates"])!=3:
            raise AssertionError("Expected exactly support/query/final backbone inputs")
        query_gate=report["provider_input_gates"][1]
        query_context=episode.query_task.context
        expected_gate=(query_context.allowed & (query_context.confidence>0) &
                       torch.isfinite(query_context.uv).all(-1) & query_context.frame_valid[:,None]).any(-1).cpu().tolist()
        if query_gate["valid_frame"]!=expected_gate:
            raise AssertionError("Observed provider valid_frame differs from actual fresh evidence")
        report["query_actual_evidence_gate_verified"]=True
        if len(obs.frame_ids)>9:
            report["query_frame9_actual_valid_frame"]=query_gate["valid_frame"][9]
        matched={"diagnostic_only":True,"trained_adapter":False,"method_benefit_evidence":False,
                 "camera_source":obs.metadata["camera_source"],"same_final_proposal_and_masks":True,
                 "final_task_cache_key":episode.final_task.cache_key,"backbone_steps":core.steps}
        report["outputs"]={}
        for name,prediction in [("frozen",frozen),("static",static),("ttt",result.prediction)]:
            destination=save_prediction(output/name,prediction,obs.to(device),metadata=matched,
                          adaptation=result if name=="ttt" else None,
                          observed_mask=episode.O,deployment_missing=episode.H,reserved_check=episode.V)
            report["outputs"][name]={"path":str(destination),"sha256":sha256_file(destination)}
        import numpy as np
        exported={name:dict(np.load(output/name/"motion.npz",allow_pickle=False)) for name in ("frozen","static","ttt")}
        metadata_keys=("observed_mask","deployment_missing","reserved_check","timestamps","frame_ids","frame_valid")
        if not all(np.array_equal(exported["frozen"][key],exported[name][key]) for name in ("static","ttt") for key in metadata_keys):
            raise AssertionError("Control outputs have different masks or frame metadata")
        fallback_exact=all(np.array_equal(exported["static"][key],exported["ttt"][key]) for key in exported["static"])
        if result.fallback and not fallback_exact:raise AssertionError("Fallback differs from static W0 output")
        report["export_controls_verified"]={"identical_H_O_V_and_frame_metadata":True,
                                           "fallback_exactly_matches_static_all_arrays":fallback_exact if result.fallback else None,
                                           "finite_outputs":True,"mesh_world_shape":list(exported["ttt"]["mesh_world"].shape)}
        report["backbone_calls"]=core.calls;report["peak_allocated_gib"]=torch.cuda.max_memory_allocated()/2**30
        report["RGB_reextract_seconds"]=sum(row["seconds"] for row in report["events"] if row["kind"]=="masked_rgb_reextract")
        report["frozen_sampling_seconds"]=sum(row["seconds"] for row in report["events"] if row["kind"]=="frozen_motion_sampling")
        report["success"]=True
        print(json.dumps({k:report[k] for k in ["success","selected_step","fallback","one_finite_nonzero_fast_update","masks","timings","peak_allocated_gib"]}),flush=True)
    except Exception as error:
        report["failure"]={"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()}
        raise
    finally:
        report["total_seconds"]=time.perf_counter()-start
        (output/"integration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
