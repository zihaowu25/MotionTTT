"""Isolated cached costs including this validation implementation's audit overhead."""
import json,time,fcntl
from pathlib import Path
import numpy as np,torch
from motionttt.motion_evidence.runtime import OUT,plan,inputs,teacher,run,configs,variant
from motionttt.expansion.common import adapter,order,retained,write,sha256_file

def cases():
    groups={}
    for r in plan()['development']:
        if not retained(r):groups.setdefault(r['job']['source_group'],[]).append(r)
    return [min(groups[s],key=lambda r:order(r['job']['id'])) for s in sorted(groups,key=order)[:6]]

def worker(rank,workers):
    cfgs=[c for c in configs('development') if c['basis_seed']==20261005 and c['mode'] in ('uv','uv_pairs','delta')]
    for row in cases()[rank::workers]:
        lockpath=OUT/'cost_profile/cases'/row['job']['id']/'profiling.lock';lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            ep,cache=inputs(row);t,_=teacher(row)
            for cfg in cfgs:
                name=variant(cfg);dest=OUT/'cost_profile/cases'/row['job']['id']/(name+'.json')
                if dest.exists():continue
                a=adapter();a.generate(cache['final'],a.initial_weight());timings=[];peaks=[];statuses=[]
                for repeat in range(3):
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();outs,trace=run(a,cache,ep,t,cfg['lr'],mode=cfg['mode'],policy=cfg['policy'],clip=cfg['clip']);torch.cuda.synchronize();timings.append(time.perf_counter()-start);peaks.append(torch.cuda.max_memory_allocated()/2**30);statuses.append(trace['status'])
                    with np.load(OUT/'predictions'/row['job']['id']/name/'motion.npz',allow_pickle=False) as z:assert np.max(np.abs(outs[3].centered_mesh.detach().cpu().numpy()-z['centered_mesh']))<1e-5
                a.close();write(dest,{'variant':name,'seconds':timings,'peak_memory_gib':peaks,'statuses':statuses,'configuration':cfg,'labels_read':False,'source_sha256':sha256_file(Path(__file__))})

def summarize():
    records=[json.loads(f.read_text()) for f in (OUT/'cost_profile/cases').glob('*/*.json')];methods={}
    for name in sorted({r['variant'] for r in records}):
        rs=[r for r in records if r['variant']==name];ts=[x for r in rs for x in r['seconds']];methods[name]={'conditions':len(rs),'median_seconds':float(np.median(ts)),'p95_seconds':float(np.quantile(ts,.95)),'peak_memory_gib':max(x for r in rs for x in r['peak_memory_gib'])}
    write(OUT/'cost_profile/summary.json',{'methods':methods,'isolated_per_gpu':True,'scope':'cached validation execution includes frozen teacher consistency generation and post-update loss audit; excludes RGB and support-cache preparation','directly_comparable_to_legacy_production_profile':False,'plan_sha256':sha256_file(OUT/'plan.json')})
