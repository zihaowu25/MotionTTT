"""Isolated warmed cached-generation costs, kept separate from RGB preparation."""
import json,time,dataclasses
from pathlib import Path
import torch,numpy as np
from .common import *
from .update import run
from .stability import lock,configuration,name


def specs():
    e3=lock();ss,bs=e3['three_seed_pairs'][0];result=[]
    for candidate in e3['candidates']:
        for policy,steps,trend in [('sgd',n,None) for n in (1,3,5)]+[('clip',3,None),('bound',3,None)]+[('sgd',3,t) for t in e3['trend_supports']]:
            cfg=configuration(candidate,bs,ss,policy,steps,trend);result.append((name(cfg),cfg))
    result.extend([('B0',{'steps':0,'kind':'original','basis_seed':20261005,'key':'original'}),('M0',{'steps':3,'kind':'original','basis_seed':20261005,'key':'original','lr':BASE_LR}),('T2',{'steps':3,'kind':'original','basis_seed':20261005,'key':'original','lr':BASE_LR,'mode':'full2d'}),('O2_time_budget',{'steps':0,'sampling_steps':json.loads((OLD/'controls/config.json').read_text())['O2_steps'],'kind':'original','basis_seed':20261005,'key':'original'})])
    return result


def cases():
    rows=load_plan()['development'];by_source={}
    for row in rows:
        by_source.setdefault(row['job']['source_group'],[]).append(row)
    return [min(by_source[source],key=lambda r:order(r['job']['id'])) for source in sorted(by_source,key=order)[:6]]


def worker(rank,workers):
    for row in cases()[rank::workers]:
        for variant,cfg in specs():
            path=OUT/'cost_profile/cases'/row['job']['id']/(variant+'.json')
            if path.exists():continue
            if retained(row):write(path,{'status':'unavailable','reason':row['reason'],'variant':variant});continue
            ep,cache=original_inputs(row)
            if cfg.get('support_source')=='observed':
                fresh,cc,_=support_inputs(row,cfg['key'],cfg['support_seed'],cfg['track'])
                if fresh is None:ep=dataclasses.replace(ep,support=[])
                else:ep,cache=fresh,cc
            a=adapter(cfg['kind'],cfg['basis_seed']);a.provider.steps=cfg.get('sampling_steps',50)
            # Warm the loaded networks and allocator before profiling.
            a.generate(cache['final'],a.initial_weight());timings=[];statuses=[];peaks=[]
            for repeat in range(3):
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                if cfg['steps']==0:prediction,_=a.generate(cache['final'],a.initial_weight());status='complete'
                else:
                    outputs,_,trace=run(a,cache,ep,lr=cfg.get('lr',BASE_LR),steps=cfg['steps'],mode=cfg.get('mode','similarity'),policy=cfg.get('policy','sgd'),clip=cfg.get('clip'),bound=cfg.get('bound'),save_steps=(cfg['steps'],));prediction=outputs[cfg['steps']];status=trace['status']
                torch.cuda.synchronize();timings.append(time.perf_counter()-start);statuses.append(status);peaks.append(torch.cuda.max_memory_allocated()/2**30)
                sealed=result_path(row,variant)/'motion.npz'
                if sealed.exists():
                    with np.load(sealed,allow_pickle=False) as z:
                        assert np.max(np.abs(prediction.mesh_world.detach().cpu().numpy()-z['mesh_world']))<1e-5
            a.provider.steps=50;a.close()
            write(path,{'id':row['job']['id'],'source_group':row['job']['source_group'],'variant':variant,'seconds':timings,'status':statuses,'peak_memory_gib':peaks,'configuration':cfg,'labels_read':False,'module_sha256':sha256_file(Path(__file__)),'scope':'warm cached world generation plus updates; excludes RGB/frontend/support proposal preparation','isolated_gpu_process':True})
            print('profiled',row['job']['id'],variant,flush=True)


def summarize():
    entries=[json.loads(p.read_text()) for p in (OUT/'cost_profile/cases').glob('*/*.json')];methods={}
    for variant,cfg in specs():
        records=[r for r in entries if r['variant']==variant and 'seconds' in r];timings=[t for r in records for t in r['seconds']]
        methods[variant]={'conditions':len(records),'repeats':len(timings),'median_seconds':float(np.median(timings)) if timings else None,'p95_seconds':float(np.quantile(timings,.95)) if timings else None,'peak_memory_gib':max([v for r in records for v in r['peak_memory_gib']],default=None),'fallbacks':sum(s=='fallback' for r in records for s in r['status'])}
    write(OUT/'cost_profile/summary.json',{'methods':methods,'cases':[r['job']['id'] for r in cases()],'preselected_by_SHA':True,'profiled_support_seed':11,'repeats':3,'scope':'cached warmed world motion generation and TTT updates, excludes RGB and physical support reconstruction','end_to_end_advantage_established':False,'preparation_cost_measurement':str(OUT/'cost_initial_measurement.json')})
