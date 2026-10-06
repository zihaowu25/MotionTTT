"""Fresh strict-FP32 native sampling controls and measured baseline cost."""
import time,json
from pathlib import Path
import torch
from .common import *

def worker(rank,workers):
    plan=load_plan();controls=json.loads((OLD/'controls/config.json').read_text());steps=controls['O2_steps']
    for row in plan['development'][rank::workers]:
        if retained(row):continue
        ep,cache=original_inputs(row);a=adapter();configuration={'stage':'native_sampling_control','kind':'original','sampling_steps':steps,'parameter_training':False,'module_sha256':sha256_file(Path(__file__)),'old_control_config_sha256':sha256_file(OLD/'controls/config.json')}
        if not completed(row,'O2_time_budget',configuration):
            a.provider.steps=steps;torch.cuda.synchronize();start=time.perf_counter();prediction,_=a.generate(cache['final'],a.initial_weight());torch.cuda.synchronize();seconds=time.perf_counter()-start;a.provider.steps=50
            status='complete'
            if not torch.isfinite(prediction.mesh_world).all():prediction,_=a.generate(cache['final'],a.initial_weight());status='fallback'
            seal_prediction(row,'O2_time_budget',prediction,ep.targets,{'configuration':configuration,'status':status,'seconds':seconds,'labels_read':False,'steps':steps,'strict_equal_budget':False})
        if (result_path(row,'B0')/'receipt.json').exists():
            receipt=json.loads((result_path(row,'B0')/'receipt.json').read_text())
            if 'profiled_generation_seconds' not in receipt:
                torch.cuda.synchronize();start=time.perf_counter();prediction,_=a.generate(cache['final'],a.initial_weight());torch.cuda.synchronize();seconds=time.perf_counter()-start
                import numpy as np
                with np.load(result_path(row,'B0')/'motion.npz',allow_pickle=False) as z:assert np.max(np.abs(prediction.mesh_world.detach().cpu().numpy()-z['mesh_world']))<1e-5
                receipt.update(profiled_generation_seconds=seconds,timing_scope='warm cached world generation; no frontend/support construction');write(result_path(row,'B0')/'receipt.json',receipt)
        a.close();print('native controls',row['job']['id'],flush=True)
