"""Source-paired development statistics; never selects on an unseen test."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .runtime import OUT, write, gate
from motionttt.runtime import sha256_file

FIELDS=['full_hidden_pve_mm','full_raster_clear_pve_mm','full_all_pve_mm','hidden_595_pve_mm','visible_595_pve_mm','all_595_pve_mm','lod21_centered_mpjpe_mm','boundary_velocity_error_mm_s','acceleration_error_mm_s2']

def summarize():
    gate(); runs={}; sources={}; results={}
    for path in sorted((OUT/'evaluation').glob('*.json')):
        x=json.loads(path.read_text())
        if 'records' not in x:continue
        runs[path.stem]=x['records']; sources[path.stem]={'path':str(path),'sha256':sha256_file(path)}
        summaries={}
        for variant in sorted({n for r in x['records'] for n in r['metrics']}):
            groups=defaultdict(list)
            for r in x['records']:
                if variant in r['metrics']:groups[r['source_group']].append(r['metrics'][variant])
            summaries[variant]={f:float(np.mean([np.mean([m[f] for m in v if m.get(f) is not None]) for v in groups.values() if any(m.get(f) is not None for m in v)])) if any(m.get(f) is not None for v in groups.values() for m in v) else None for f in FIELDS}
            summaries[variant].update(sources=len(groups),conditions=sum(map(len,groups.values())),input_unavailable=sum(r['input_unavailable'] for r in x['records']),fallbacks=sum(m['status']=='fallback' for v in groups.values() for m in v))
        results[path.stem]=summaries
    fixed=runs.get('fixed_similarity')
    selection={}; rng=np.random.default_rng(20261007)
    for name in ('similarity_historical','full2d_historical','similarity_varied','full2d_varied'):
        files=[k for k in runs if k.startswith(name+'_seed') and k.endswith('_n256')]
        if len(files)!=3 or fixed is None: continue
        base={r['id']:r for r in fixed}; gains=defaultdict(list); vis=defaultdict(list); speed=defaultdict(list); full=defaultdict(list)
        tailc=[];tailm=[];seed_gains={};candidate_sources=set()
        for file in files:
            sg=defaultdict(list)
            for r in runs[file]:
                if r['id'] not in base or not r['metrics'] or not base[r['id']]['metrics']:continue
                c=r['metrics']['TTT']; m=base[r['id']]['metrics']['TTT']; b=base[r['id']]['metrics']['B0']; source=r['source_group']
                if any(c.get(f) is None or m.get(f) is None for f in ('hidden_595_pve_mm','visible_595_pve_mm','boundary_velocity_error_mm_s','full_hidden_pve_mm')):continue
                candidate_sources.add(source); g=m['hidden_595_pve_mm']-c['hidden_595_pve_mm'];gains[source].append(g);sg[source].append(g)
                vis[source].append(c['visible_595_pve_mm']-m['visible_595_pve_mm']);speed[source].append(c['boundary_velocity_error_mm_s']-m['boundary_velocity_error_mm_s']);full[source].append(m['full_hidden_pve_mm']-c['full_hidden_pve_mm'])
                tailc.append(c['hidden_595_pve_mm']-b['hidden_595_pve_mm']>5);tailm.append(m['hidden_595_pve_mm']-b['hidden_595_pve_mm']>5)
            seed_gains[file]=float(np.mean([np.mean(v) for v in sg.values()])) if sg else None
        if not gains:continue
        gv=np.array([np.mean(gains[k]) for k in sorted(gains)])
        def avg(d):return float(np.mean([np.mean(v) for v in d.values()]))
        boot=gv[rng.integers(len(gv),size=(10000,len(gv)))].mean(1)
        values=dict(gain_595_mm=float(gv.mean()),full_gain_mm=avg(full),source_win_rate=float((gv>0).mean()),sources=len(gv),visible_increase_mm=avg(vis),boundary_velocity_increase_mm_s=avg(speed),tail_increment=float(np.mean(tailc)-np.mean(tailm)),seed_gains=seed_gains,gain_CI95=np.quantile(boot,[.025,.975]).tolist())
        checks=dict(hidden=values['gain_595_mm']>=1,source_wins=values['source_win_rate']>=.7,seeds=all(v is not None and v>0 for v in seed_gains.values()),visible=values['visible_increase_mm']<=.5,boundary=values['boundary_velocity_increase_mm_s']<=1,tail=values['tail_increment']<=.02,full=values['full_gain_mm']>0)
        selection[name]=dict(values,checks=checks,promoted=all(checks.values()))
    promoted=sorted([n for n,x in selection.items() if x['promoted']],key=lambda n:(-selection[n]['gain_595_mm'],n))[:2]
    write(OUT/'summary/development.json',dict(protocol_sha256=sha256_file(OUT/'plan.json'),evaluations=sources,methods=results,selection=selection,promoted=promoted,unseen_test=False,complete_pilot_grid=len(selection)==4,stage='P1',official_benchmark=False))
    return promoted
