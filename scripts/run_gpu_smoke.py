"""Single-GPU released-feature checks, not an RGB benchmark or TTT experiment."""
import argparse, copy, hashlib, json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from motionttt.paths import ProjectPaths
from motionttt.data.diagnostics import load_observations
from motionttt.data.geometry import project_reference_mesh
from motionttt.backbones.released_feature_provider import create_provider, released_batch
from motionttt.observations.frame_dropout import remove_frames

def batch_hash(batch):
    h=hashlib.sha256()
    for key in sorted(batch):
        array=batch[key].detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode());h.update(array.tobytes())
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--paths")
    parser.add_argument("--steps",type=int,default=50)
    args=parser.parse_args();paths=ProjectPaths.load(args.paths)
    assert torch.cuda.device_count()==1, "Expose exactly one idle GPU"
    selected=json.loads(paths.asset("manifests/gpu_selection.json").read_text())
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != selected["uuid"]:
        raise ValueError("Use the selected GPU UUID")
    state=subprocess.check_output(["nvidia-smi","-i",visible,"--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip()
    memory,util=[int(x.strip()) for x in state.split(",")]
    if memory>200 or util>5:
        raise RuntimeError("Selected GPU is no longer idle")
    torch.set_num_threads(4)
    torch.manual_seed(20261002);np.random.seed(20261002)
    provenance=json.loads(paths.asset("manifests/upstream_resources.json").read_text())
    rows=[json.loads(line) for line in paths.dataset("MotionTTT-diagnostics/released_rich/manifests/clips.jsonl").read_text().splitlines()]
    obs=load_observations(rows[0])
    batch=released_batch(obs)
    missing=torch.zeros(120,dtype=torch.bool,device="cuda");missing[48:64]=True
    dropped=remove_frames(batch,missing)
    assert all(torch.count_nonzero(dropped[k][:,missing])==0 for k in ["lo6d_mesh2d","imgfeat","valid_frame"])
    assert all(torch.equal(batch[k][:,~missing],dropped[k][:,~missing]) for k in ["lo6d_mesh2d","imgfeat","valid_frame"])
    camera_error=float((batch["cam_motion"][0,0,:,:3]-torch.eye(3,device="cuda")).abs().max())
    assert camera_error<1e-5
    started=time.perf_counter()
    provider=create_provider(paths.external_backbone_root,paths.asset("checkpoints/external/reconstruction"))
    model_load_seconds=time.perf_counter()-started
    records=[];outputs={}
    for name,conditions in [("observed",batch),("frame_dropout",dropped)]:
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        result=provider.reconstruct_motion({k:v.clone() for k,v in conditions.items()},
                  steps=args.steps,cs_guide_scale=100,ws_guide_scale=[1.0,200.0,0.0],include_smpl=False)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        assert all(not v.is_floating_point() or torch.isfinite(v).all() for v in result.values())
        assert result["pred_lod6_world"].shape==(120,595,3)
        outputs[name]=result
        key=batch_hash(conditions)
        cache_meta={"schema_version":1,"protocol":"released_feature_frame_dropout_diagnostic",
                    "input_sha256":key,"upstream":provenance,"steps":args.steps,
                    "cs_guidance":100,"ws_guidance":[1.0,200.0,0.0],"cutoff_freq":0.2,
                    "include_smpl":False,"height_protocol":"unknown","seed":20261002,
                    "torch":torch.__version__}
        cache_key=hashlib.sha256(json.dumps(cache_meta,sort_keys=True).encode()).hexdigest()
        target=paths.asset("cache/proposals")/("released-"+name+"-"+cache_key[:16]+".npz")
        np.savez_compressed(target,**{k:v.cpu().numpy() for k,v in result.items()})
        target.with_suffix(".json").write_text(json.dumps(cache_meta,indent=2))
        records.append({"condition":name,"input_sha256":key,"seconds":seconds,
                        "peak_allocated_gib":torch.cuda.max_memory_allocated()/1024**3,
                        "proposal":str(target),"cache_key":cache_key,"output_shape":[120,595,3]})
    observed=outputs["observed"]["pred_lod6_world"].cuda()
    changed=outputs["frame_dropout"]["pred_lod6_world"].cuda()
    difference=float((observed-changed).abs().mean())
    assert difference>0, "Dropped evidence must change the reconstruction"
    mesh=observed
    reference_from_camera=batch["cam_motion"][0]
    full=torch.eye(4,device="cuda").expand(120,4,4).clone()
    full[:,:3,:]=reference_from_camera
    uv,depth=project_reference_mesh(mesh,torch.linalg.inv(full),batch["cam_k"][0])
    visible=(batch["lo6d_mesh2d"][0,...,-1]>10)&(depth>0)
    error=torch.linalg.vector_norm(uv-batch["lo6d_mesh2d"][0,...,:2],dim=-1)
    pixel_error=float(error[visible].mean()) if visible.any() else None
    report={"protocol":"released_feature_frame_dropout_diagnostic","clip":rows[0]["clip_id"],
            "gpu":torch.cuda.get_device_name(0),"physical_gpu_index":selected["index"],"visible_device":os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch":torch.__version__,"model_load_seconds":model_load_seconds,"steps_per_stage":args.steps,
            "height_protocol":"unknown (-1), raw annotation height omitted",
            "dropout_frame_indices":[48,64],"dropout_seconds":None,"camera_reference_error":camera_error,
            "runs":records,"mean_mesh_change_m":difference,"observed_reprojection_mean_px":pixel_error,
            "all_outputs_finite":True,"gt_accuracy_evaluated":False,"ttt_evaluated":False,
            "rgb_occlusion_evaluated":False}
    paths.asset("diagnostics/gpu_smoke.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
