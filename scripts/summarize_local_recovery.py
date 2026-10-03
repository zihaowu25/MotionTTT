"""Report every declared control and source-clustered paired differences."""
from pathlib import Path
import sys,json,statistics,collections
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'assets/runs/local_recovery_v2/acceptance'
def main():
 rows=[json.loads(f.read_text()) for f in sorted(OUT.glob('*/*/metrics.json'))]
 if len(rows)!=108 or len({(r['task_id'],r['control']) for r in rows})!=108:raise ValueError('Incomplete paired acceptance')
 metrics=['erased_region_centered_pve_mm','outside_erased_region_centered_pve_mm','centered_mpjpe_mm','relative_root_error_mm','maximum_root_deviation_from_proposal_mm','root_error_mm']
 controls={}
 for c in sorted({r['control'] for r in rows}):
  q=[r for r in rows if r['control']==c];ad=[r['adaptation'] for r in q if r['adaptation']]
  controls[c]={m:statistics.mean(r['metrics'][m] for r in q) for m in metrics}
  controls[c].update(cases=len(q),selected_updates=sum(a['selected_step']>0 for a in ad),fallbacks=sum(a['fallback'] for a in ad),
   query_guard_rejections=sum(t.get('guard_pass') is False for a in ad for t in a['trace']),
   mean_cached_inference_seconds=statistics.mean(r['seconds'] for r in q))
 lookup={(r['task_id'],r['control']):r for r in rows};pairs={}
 for c in ['fixed_ttt_absolute','fixed_ttt_relative','fixed_ttt_relative_lr10','bounded_ttt_relative','legacy_ttt_absolute']:
  base='fixed_static' if c.startswith('fixed') else ('bounded_static' if c.startswith('bounded') else 'legacy_static')
  details=[];by_source=collections.defaultdict(list)
  for task in sorted({r['task_id'] for r in rows}):
   static=lookup[task,base];updated=lookup[task,c];gain=static['metrics']['erased_region_centered_pve_mm']-updated['metrics']['erased_region_centered_pve_mm']
   outside_gain=static['metrics']['outside_erased_region_centered_pve_mm']-updated['metrics']['outside_erased_region_centered_pve_mm']
   by_source[updated['clip_id']].append(gain);details.append({'task_id':task,'erased_region_gain_mm':gain,'outside_region_gain_mm':outside_gain,'selected_step':updated['adaptation']['selected_step']})
  values=np.array([np.mean(v) for v in by_source.values()]);rng=np.random.default_rng(20261004);bootstrap=rng.choice(values,(10000,len(values)),replace=True).mean(1)
  pairs[c]={'baseline':base,'mean_erased_region_gain_mm':float(np.mean([x['erased_region_gain_mm'] for x in details])),
      'condition_wins':sum(x['erased_region_gain_mm']>1e-6 for x in details),'condition_losses':sum(x['erased_region_gain_mm']<-1e-6 for x in details),
      'independent_sources':len(values),'source_mean_gains_mm':{k:float(np.mean(v)) for k,v in by_source.items()},
      'source_bootstrap_95_interval_mm':np.quantile(bootstrap,[.025,.975]).tolist(),'details':details}
 audit=[]
 for f in sorted((ROOT/'assets/preparation/local_recovery_v2').glob('reliability_audit_*.json')):audit.extend(json.loads(f.read_text()))
 reliability={mode:{key:statistics.mean(r[key] for r in audit if r['mode']==mode) for key in ['coverage','mean_error_px','outlier_gt_20px_fraction']} for mode in ['base','strict']}
 summary={'engineering_tests_completed':True,'formal_training_started':False,'outputs':108,'validation_sources':4,'conditions_per_source':3,
  'controls':controls,'paired':pairs,'reliability_audit':reliability,'pilot_weights_scope':'existing v1 meta weights transferred; no new converged training',
  'protocol':'actual RGB image bands, single-person ambiguous frames excluded','natural_visibility_verified':False,'formal_benchmark':False,
  'cached_inference_excludes':'RGB frontends, frozen proposal preparation, data I/O','thresholds_predeclared':True,'all_learning_rates_reported':True,
  'interpretation':'Small diagnostic paired gains; insufficient evidence of robust generalization or real natural-occlusion benefit.'}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'results.json').write_text(json.dumps(rows,indent=2))
 labels=['Frozen','Legacy static','Fixed static','Abs TTT lr1','Rel TTT lr1','Rel TTT lr10','Bounded TTT']
 order=['frozen','legacy_static','fixed_static','fixed_ttt_absolute','fixed_ttt_relative','fixed_ttt_relative_lr10','bounded_ttt_relative']
 fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
 for ax,key,title in zip(axes,['erased_region_centered_pve_mm','relative_root_error_mm'],['Pixel-erased region: centered surface error','Relative root trajectory error']):
  values=[controls[c][key] for c in order];bars=ax.barh(labels,values,color=['#94a3b8','#f59e0b','#60a5fa','#38bdf8','#a78bfa','#8b5cf6','#22c55e']);ax.invert_yaxis();ax.set_xlabel('mm, lower is better');ax.set_title(title);ax.spines[['top','right']].set_visible(False)
  for bar,v in zip(bars,values):ax.text(v+.15,bar.get_y()+bar.get_height()/2,f'{v:.2f}',va='center',fontsize=9)
  ax.set_xlim(0,max(values)*1.15)
 fig.suptitle('4 held-out source clips x 3 image bands; diagnostic pilot');fig.savefig(OUT/'paired_metrics.png',dpi=170);plt.close(fig)
 print(json.dumps({'outputs':len(rows),'controls':controls,'paired':{k:{x:v[x] for x in ['mean_erased_region_gain_mm','condition_wins','condition_losses','source_bootstrap_95_interval_mm']} for k,v in pairs.items()},'reliability':reliability},indent=2))
if __name__=='__main__':main()
