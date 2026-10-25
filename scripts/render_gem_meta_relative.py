"""Actual same-frame meshes for relative-Meta paired controls."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_relative as e
import render_gem_ttt_diagnosis as r
def prepare():
    p=e.bound();s=e.read(e.OUT/'summary.json');ids=list(p['visual_representatives']);extra=[]
    for n in ['relative_v1_relative11','relative_v1_relative29']:
        i=s['results'][n]['metrics']['tail']['worst_ids'][0]
        if i not in ids:ids.append(i);extra.append(i)
    aliases=dict(zip(['GT',*e.METHODS],['GT','Frozen','Fixed+Visible','HV/S11','Relative/S11','HV/S29','Relative/S29']))
    e.rt.write(e.OUT/'visual/selection.json',dict(ids=ids,methods=e.METHODS,aliases=aliases,
      method_roots={n:str(e.OUT) for n in e.METHODS},predeclared_ids=p['visual_representatives'],
      posthoc_worst_ids=extra,summary_sha=e.rt.sha(e.OUT/'summary.json'),plan_sha=e.rt.sha(e.OUT/'plan.json'),
      renderer_sha=e.rt.sha(ROOT/'scripts/render_gem_ttt_diagnosis.py'),wrapper_sha=e.rt.sha(__file__),
      continuous_playback=False,actual_review_required=True))
def selection():
    p=e.read(e.OUT/'visual/selection.json');assert p['summary_sha']==e.rt.sha(e.OUT/'summary.json');return p
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('action',choices=['plan','render']);q.add_argument('--rank',type=int,default=0);q.add_argument('--workers',type=int,default=8);x=q.parse_args()
    if x.action=='plan':prepare()
    else:r.OUT=e.OUT;r.selection=selection;r.run(x.rank,x.workers)

