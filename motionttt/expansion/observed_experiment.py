"""Observed-v2 E1 evaluation with explicit physical input audit release."""
import dataclasses,json,torch
from pathlib import Path
from .common import *
from .update import run
from .observed_prepare import phase_sha

def worker(rank,workers,key='same_matched_near'):
    p=load_plan();review=json.loads((OUT/'observed_v2_audit/review.json').read_text())
    assert review['approved'] and review['actual_image_inspection']
    assert review['plan_sha256']==sha256_file(OUT/'plan.json')
    assert review['export_sha256']==sha256_file(OUT/'observed_v2_audit/export.json')
    for row in p['development'][rank::workers]:
        for seed in SUPPORT_SEEDS:
            cfg={'stage':'E1','kind':'original','basis_seed':20261005,'support_seed':seed,'key':key,'track':'observed_v2','lr':BASE_LR,'steps':3,'update_policy':'sgd','phase_source_sha256':phase_sha(),'module_sha256':sha256_file(Path(__file__))}
            variant=f'E1_observed_v2_{key}_s{seed}'
            if completed(row,variant,cfg):continue
            if retained(row):
                write(result_path(row,variant)/'receipt.json',dict(complete=True,labels_read=False,status='unavailable',reason=row['reason'],configuration=cfg,configuration_sha256=digest(cfg),plan_sha256=sha256_file(OUT/'plan.json'),condition_id=row['job']['id'],source_group=row['job']['source_group'],variant=variant,seconds=0.));continue
            ep,cache=original_inputs(row);fresh,cc,receipt=support_inputs(row,key,seed,'observed_v2')
            assert receipt['phase_source_sha256']==phase_sha()
            if fresh is None:ep=dataclasses.replace(ep,support=[])
            else:ep,cache=fresh,cc
            a=adapter();torch.cuda.reset_peak_memory_stats();outputs,_,meta=run(a,cache,ep,save_steps=(3,));meta.update(configuration=cfg,spec=a.spec(),support_receipt_sha256=sha256_file(support_dir(row,key,seed,'observed_v2')/'receipt.json'),peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
            seal_prediction(row,variant,outputs[3],ep.targets,meta);a.close()
        print('observed-v2 predicted',row['job']['id'],flush=True)
