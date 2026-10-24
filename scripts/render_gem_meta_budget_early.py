"""Preselected primary-method media, exported before final outcome-based worst cases."""
import sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_budget as exp
import render_gem_ttt_diagnosis as renderer
OUT=exp.OUT/'early_visual'
def selection():return exp.read(OUT/'selection.json')
def prepare():
 p=exp.bound();methods=['g0','fixed_visible','H_s11_n64','HV_s11_n64','H_s11_n128','HV_s11_n128']
 val=dict(ids=p['visual_representatives'],methods=methods,method_roots={m:str(exp.OUT) for m in methods},
 aliases={'GT':'GT','g0':'Frozen','fixed_visible':'Fixed+Visible','H_s11_n64':'H64/S11','HV_s11_n64':'HV64/S11','H_s11_n128':'H128/S11','HV_s11_n128':'HV128/S11'},
 plan_sha=exp.rt.sha(exp.OUT/'plan.json'),selection='Four source-SHA representatives declared before outcomes',
 wrapper_sha=exp.rt.sha(__file__),renderer_sha=exp.rt.sha(ROOT/'scripts/render_gem_ttt_diagnosis.py'),
 actual_review_required=True,continuous_playback=False)
 if (OUT/'selection.json').exists():assert selection()==val
 else:exp.rt.write(OUT/'selection.json',val)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','render']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 if a.action=='plan':prepare()
 else:
  renderer.OUT=OUT;renderer.selection=selection;renderer.run(a.rank,a.workers)
