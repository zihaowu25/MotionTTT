"""Frozen converter and renderer reuse after new predictions are sealed."""
import json,collections
from pathlib import Path
import numpy as np
from motionttt.motion_evidence.runtime import OUT,plan
from motionttt.expansion.common import write,sha256_file,BASIS_SEEDS,order,retained
from motionttt.expansion import common as legacy
from motionttt.expansion import body

def selection():
    rates=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers'];paired=json.loads((OUT/'evaluation/development/paired.json').read_text());policy=min(('sgd','clip'),key=lambda p:(-paired['methods']['delta_'+p]['gain_mm'],p))
    names=['B0','M0','M0_basis20261006','M0_basis20261007','T2','O2_time_budget']
    for mode,pol in [('delta',policy),('uv_pairs',policy)]:names.extend(f'{mode}_{pol}_b{s}_m{rates[mode]}_capsule' for s in BASIS_SEEDS)
    return names,{'policy':policy,'diagnostic_development_selection':True,'not_new_test':True,'paired_sha256':sha256_file(OUT/'evaluation/development/paired.json')}

def setup():
    p=plan();names,sel=selection();refs=['B0','M0','M0_basis20261006','M0_basis20261007','T2','O2_time_budget'];bindings=[]
    for row in p['development']:
        if retained(row):continue
        for name in refs:
            target=legacy.result_path(row,name);link=OUT/'predictions'/row['job']['id']/name
            if not link.exists():link.symlink_to(target,target_is_directory=True)
            assert link.resolve()==target.resolve();bindings.append({'id':row['job']['id'],'name':name,'receipt_sha256':sha256_file(target/'receipt.json')})
    write(OUT/'asset_phase.json',{'plan_sha256':sha256_file(OUT/'plan.json'),'source_sha256':sha256_file(Path(__file__)),'converter_module_sha256':sha256_file(Path(body.__file__)),'selection':sel,'methods':names,'reference_bindings':bindings});return names,sel

def configure():
    names,sel=selection();body.OUT=OUT;body.load_plan=plan;body.methods=lambda:(names,sel)

def export(rank,workers):
    configure();body.export(rank,workers)

def evaluate():
    configure();records,summary=body.evaluate();names,sel=selection();result={}
    for refgroup in ('uv_pairs','M0','O2_time_budget'):
        fields={}
        for field in ('full_hidden_pve_mm','full_raster_clear_pve_mm','full_all_pve_mm','full_world_pve_mm','lod21_velocity_error_mm_s'):
            groups=collections.defaultdict(list)
            for row in records:
                ms=row['metrics'];changes=[]
                for seed in BASIS_SEEDS:
                    delta=next(n for n in names if n.startswith(f'delta_{sel["policy"]}_b{seed}_'))
                    ref=next(n for n in names if n.startswith(f'uv_pairs_{sel["policy"]}_b{seed}_')) if refgroup=='uv_pairs' else ('M0' if seed==20261005 else 'M0_basis'+str(seed)) if refgroup=='M0' else refgroup
                    if delta in ms and ref in ms and ms[delta].get(field) is not None and ms[ref].get(field) is not None:changes.append(ms[ref][field]-ms[delta][field])
                if len(changes)==3:groups[row['source_group']].append(np.mean(changes))
            vals=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261007);fields[field]={'gain':float(vals.mean()),'ci95':np.quantile(rng.choice(vals,(10000,len(vals))).mean(1),[.025,.975]).tolist(),'sources':len(vals)}
        result[refgroup]=fields
    write(OUT/'evaluation/full_body_paired.json',result)
