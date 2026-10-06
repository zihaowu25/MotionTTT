"""Train-only actual response verification of the initial RMS calibration."""
import json,torch
from pathlib import Path
from .common import *
from .adapter import KINDS
from .update import support_rms
from motionttt.ttt.geometry import recovery_loss,InvalidObservationGeometry

def worker(rank,workers):
    p=load_plan();cal=json.loads((OUT/'calibration/summary.json').read_text())
    for row in p['train_diagnostic'][rank::workers]:
        dest=OUT/'calibration/verified_cases'/(row['job']['id']+'.json')
        if dest.exists():continue
        r={'id':row['job']['id'],'source_group':row['job']['source_group'],'labels_read':False,'module_sha256':sha256_file(Path(__file__)),'calibration_sha256':sha256_file(OUT/'calibration/summary.json'),'variants':{}}
        if retained(row):r['status']='unavailable';write(dest,r);continue
        ep,cache=original_inputs(row)
        for bs in BASIS_SEEDS:
            for kind in KINDS:
                name=f'{kind}_b{bs}';a=adapter(kind,bs);lr=cal['variants'][name]['calibrated_lr']
                try:
                    w=a.initial_weight();loss,_=recovery_loss(a,cache,ep,w,'similarity',2);g=torch.autograd.grad(loss,w)[0]
                    r['variants'][name]={'status':'ready','actual_rms_mm':support_rms(a,cache,ep,-lr*g),'lr':lr}
                except InvalidObservationGeometry as exc:r['variants'][name]={'status':'fallback','reason':str(exc)}
                a.close()
        write(dest,r);print('verified calibrated response',r['id'],flush=True)

def summarize():
    import numpy as np
    p=load_plan();rows=[json.loads((OUT/'calibration/verified_cases'/(r['job']['id']+'.json')).read_text()) for r in p['train_diagnostic']];values={}
    for bs in BASIS_SEEDS:
        refs=[r['variants'].get(f'original_b{bs}',{}).get('actual_rms_mm') for r in rows];refs=[v for v in refs if v is not None and v>0];reference=np.median(refs) if refs else None
        for kind in KINDS:
            name=f'{kind}_b{bs}';vs=[r['variants'].get(name,{}).get('actual_rms_mm') for r in rows];vs=[v for v in vs if v is not None and v>0];median=float(np.median(vs)) if vs else None
            values[name]={'actual_median_rms_mm':median,'ratio_to_original':median/reference if median is not None and reference else None,'cases':len(vs),'linear_estimate_only':False}
    write(OUT/'calibration/response_verification.json',{'variants':values,'labels_read':False,'train_only':True,'initial_learning_rates_unchanged':True})
