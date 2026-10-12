"""One real three-frame cold extraction and identical hot frozen-evidence read."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from motionttt.runtime import select_device,sha256_file
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.backbones.external_rgb_extractor import factory


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--frontend-config",default="configs/experiments/rgb_demo_debug.json")
    parser.add_argument("--observations",default="/kling_test/gen4/wuzihao08/datasets/MotionTTT/MotionTTT-debug/real_rgb/dance_prefix12/observations/dance_prefix12.npz")
    parser.add_argument("--cache-root",default="assets/cache/extraction/evidence/real_rgb_cold_hot_20261003_v1")
    args=parser.parse_args()
    cache=Path(args.cache_root).resolve()
    if cache.exists():raise FileExistsError("Cold verification requires a new cache directory")
    report={"diagnostic_only":True,"labels_loaded":False,"success":False,"frontend_config":str(Path(args.frontend_config).resolve()),
            "source_observation_sha256":sha256_file(args.observations),"cache_root":str(cache)}
    destination=Path("assets/diagnostics/rgb_evidence_cache_cold_hot.json")
    started=time.perf_counter()
    try:
        select_device("cuda");torch.cuda.reset_peak_memory_stats()
        cfg=json.loads(Path(args.frontend_config).read_text());frontend=factory(cfg)
        stage=time.perf_counter();frontend.plugin._load_models();torch.cuda.synchronize()
        report["model_load_seconds"]=time.perf_counter()-stage
        source=load_observation_bundle(args.observations)
        names=("uv","confidence","reliable_visible","K","T_camera_from_world","image_size","timestamps","frame_ids","frame_valid","features")
        obs=replace(source,**{name:getattr(source,name)[:3].clone() for name in names},rgb_paths=source.rgb_paths[:3]).validate()
        allowed=obs.reliable_visible.clone();allowed[1]=False
        forced=torch.zeros_like(allowed);forced[1]=True
        extractor=frontend.masked_extractor
        extractor.set_cache_root(cache)
        compute_before=extractor.fingerprint()
        first=time.perf_counter();cold=extractor.extract(obs,allowed,forced_missing=forced,seed=11);torch.cuda.synchronize()
        report["cold_seconds"]=time.perf_counter()-first
        key=extractor.last_cache_key
        report["cold"]={"cache_hit":extractor.last_cache_hit,"cache_hits":extractor.cache_hits,"cache_misses":extractor.cache_misses,"plugin_calls":extractor.plugin_calls,"key":key}
        if extractor.last_cache_hit or extractor.cache_misses!=1 or extractor.plugin_calls!=1:
            raise AssertionError("Cold request must call the real frozen plugin exactly once")
        calls_before=extractor.plugin_calls
        second=time.perf_counter();hot=extractor.extract(obs,allowed,forced_missing=forced,seed=11);torch.cuda.synchronize()
        report["hot_seconds"]=time.perf_counter()-second
        report["hot"]={"cache_hit":extractor.last_cache_hit,"cache_hits":extractor.cache_hits,"cache_misses":extractor.cache_misses,"plugin_calls":extractor.plugin_calls,"key":extractor.last_cache_key}
        if not extractor.last_cache_hit or extractor.last_cache_key!=key or extractor.plugin_calls!=calls_before:
            raise AssertionError("Hot request must return the same cache key without invoking the real plugin")
        equal={name:torch.equal(getattr(cold,name),getattr(hot,name)) for name in names}
        if not all(equal.values()):raise AssertionError("Fresh and cached numerical observation fields differ")
        assert not hot.reliable_visible[1].any() and torch.count_nonzero(hot.features[1])==0
        if compute_before!=extractor.fingerprint():raise AssertionError("Actual compute fingerprint drifted during real extraction")
        extractor.set_cache_root(cache.parent/"another_cache_location")
        if extractor.fingerprint()!=compute_before:raise AssertionError("Cache path changed compute fingerprint")
        report.update(success=True,hot_did_not_call_plugin=True,all_observation_tensors_bitwise_equal=True,
                      numerical_equality=equal,cache_path_excluded_from_fingerprint=True,
                      visible_counts=hot.reliable_visible.sum(-1).tolist(),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      plugin_configuration=frontend.plugin.fingerprint(),
                      gpu=torch.cuda.get_device_name(),cuda_visible_count=torch.cuda.device_count(),
                      cache_npz_sha256=sha256_file(cache/(key+".npz")))
        print(json.dumps({key:report[key] for key in ("success","cold_seconds","hot_seconds","cold","hot","all_observation_tensors_bitwise_equal","peak_allocated_gib")}),flush=True)
    except Exception as error:
        report["failure"]={"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()}
        raise
    finally:
        report["total_seconds"]=time.perf_counter()-started
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
