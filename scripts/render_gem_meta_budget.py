"""Same-frame full-mesh visual comparison of outer-loss and training-budget controls."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_budget as exp
import render_gem_ttt_diagnosis as render

def prepare():
 p=exp.bound();s=exp.read(exp.OUT/'summary.json');ids=list(p['visual_representatives']);added=[]
 for n in ['H_s11_n128','HV_s11_n128']:
  for ident in s['results'][n]['metrics']['tail']['worst_ids'][:1]:
   if ident not in ids:ids.append(ident);added.append(ident)
 methods=exp.METHODS
 aliases={'GT':'GT','g0':'Frozen','fixed_visible':'Fixed+Visible','H_s11_n64':'H64/S11','HV_s11_n64':'HV64/S11',
 'H_s11_n128':'H128/S11','HV_s11_n128':'HV128/S11','H_s29_n64':'H64/S29','HV_s29_n64':'HV64/S29'}
 value=dict(ids=ids,methods=methods,aliases=aliases,method_roots={m:str(exp.OUT) for m in methods},
  representative_ids=p['visual_representatives'],posthoc_worst_ids=added,summary_sha=exp.rt.sha(exp.OUT/'summary.json'),
  plan_sha=exp.rt.sha(exp.OUT/'plan.json'),renderer_sha=exp.rt.sha(ROOT/'scripts/render_gem_ttt_diagnosis.py'),
  wrapper_sha=exp.rt.sha(__file__),continuous_playback=False,actual_review_required=True,
  semantics='Camera overlay, common world front/side and per-GT error gain; not displacement alone')
 exp.rt.write(exp.OUT/'visual/selection.json',value)

def selection():
 v=exp.read(exp.OUT/'visual/selection.json');assert v['summary_sha']==exp.rt.sha(exp.OUT/'summary.json');return v
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','render']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 if a.action=='plan':prepare()
 else:render.OUT=exp.OUT;render.selection=selection;render.run(a.rank,a.workers)
