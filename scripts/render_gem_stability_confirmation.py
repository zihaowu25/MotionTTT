"""Frozen representative selection plus explicit worst-tail additions."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_stability_confirmation as trial
import render_gem_ttt_diagnosis as renderer

def prepare():
    plan=trial.bound_plan();summary=trial.read(trial.OUT/'summary.json');ids=list(plan['visual_ids']);added=[]
    for name in ['fixed_capw','meta_capw']:
        ident=summary['results'][name]['metrics']['pve_h_mm']['worst_ids'][0]
        if ident not in ids:ids.append(ident);added.append(ident)
    methods=['g0',*trial.CONFIGS];aliases=dict(zip(['GT',*methods],['GT','G0','Fixed + Visible','Fixed + Cap','Meta + Visible','Meta + Cap']))
    selection=dict(ids=ids,methods=methods,aliases=aliases,plan_sha=trial.rt.sha(trial.OUT/'plan.json'),
        summary_sha=trial.rt.sha(trial.OUT/'summary.json'),wrapper_sha=trial.rt.sha(__file__),
        renderer_sha=trial.rt.sha(ROOT/'scripts/render_gem_ttt_diagnosis.py'),predeclared_ids=plan['visual_ids'],
        posthoc_worst_ids=added,continuous_playback=False)
    trial.rt.write(trial.OUT/'visual/selection.json',selection)
    print('Selected visual cases',len(ids),flush=True)

def selection():
    value=trial.read(trial.OUT/'visual/selection.json')
    assert value['summary_sha']==trial.rt.sha(trial.OUT/'summary.json')
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','render']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.stage=='plan':prepare()
    else:
        renderer.OUT=trial.OUT;renderer.selection=selection;renderer.run(a.rank,a.workers)
