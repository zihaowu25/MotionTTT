"""Paired GT/G0/original TTT/four controlled v3 variants, with explicit selection."""
import sys,argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import render_gem_ttt_diagnosis as renderer
import gem_constraints_short as experiment
rt=experiment.rt;OUT=experiment.OUT

def selection():
 rows=[r for r in rt.rows('development') if r['job']['id'] in experiment.read(OUT/'plan.json')['evaluation_ids']];groups={}
 for r in sorted(rows,key=lambda r:rt.digest(r['job']['id'])):
  if rt.sealed_inputs()[r['job']['id']]['status']=='ready':groups.setdefault(r['job']['source_group'],r)
 representatives=[r['job']['id'] for r in sorted(groups.values(),key=lambda r:rt.digest(r['job']['source_group']))[:4]]
 ids=list(representatives);worst={};best={};methods=['g0','fixed_k3']+[v+'_final' for v in experiment.VARIANTS]
 for method in methods[2:]:
  records=[json.loads(p.read_text()) for p in (OUT/'evaluation'/method).glob('*.json')]
  records=[r for r in records if r['status']=='complete' and r['metrics']['pve_h_mm'] is not None]
  ordered=sorted(records,key=lambda r:(r['baseline']['pve_h_mm']-r['metrics']['pve_h_mm'],rt.digest(r['id'])))
  worst[method]=ordered[0]['id'];best[method]=ordered[-1]['id']
  for ident in [worst[method]]:
   if ident not in ids:ids.append(ident)
 value=dict(ids=ids,representative_ids=representatives,worst_by_method=worst,best_by_method=best,methods=methods,
            aliases=dict(zip(methods,['G0','Original TTT']+list(experiment.VARIANTS))),summary_sha=rt.sha(OUT/'summary.json'),
            wrapper_sha=rt.sha(Path(__file__)),renderer_sha=rt.sha(ROOT/'scripts/render_gem_ttt_diagnosis.py'),
            continuous_playback=False,selection='4 source-SHA representatives plus per-candidate worst, posthoc extremes are illustrative only')
 rt.write(OUT/'visual/selection.json',value);return value

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 renderer.OUT=OUT;renderer.selection=selection;renderer.run(a.rank,a.workers)
