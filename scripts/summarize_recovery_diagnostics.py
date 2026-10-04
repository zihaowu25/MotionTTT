"""Source-group paired summaries and diagnostic plots; no test data."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

def paired_summary(rows,name,selected=False):
 values=[]
 for r in rows:
  v=r['variants'].get(name)
  if v is None or not v['trace'] or r['base_metrics']['erased_pve_mm'] is None:continue
  m=v['selected_metrics'] if selected else v['trace'][-1]['metrics']
  if m['erased_pve_mm'] is None:continue
  values.append((r['source_group'],r['clip_id'],r['base_metrics']['erased_pve_mm']-m['erased_pve_mm']))
 groups={}
 for source,clip,gain in values:groups.setdefault(source,{}).setdefault(clip,[]).append(gain)
 a=np.array([np.mean([np.mean(v) for v in c.values()]) for c in groups.values()]);rng=np.random.default_rng(20261004);means=a[rng.integers(0,len(a),(10000,len(a)))].mean(1) if len(a) else []
 return {'conditions':len(values),'clips':len({x[1] for x in values}),'sources':len(a),'condition_mean_gain_mm':float(np.mean([x[2] for x in values])) if values else None,'equal_source_mean_gain_mm':float(a.mean()) if len(a) else None,'source_bootstrap_95_ci_mm':np.quantile(means,[.025,.975]).tolist() if len(a) else None,'positive_conditions':sum(x[2]>0 for x in values),'negative_conditions':sum(x[2]<0 for x in values)}
def main(out):
 records=[json.loads(p.read_text()) for p in (out/'cases').glob('*/diagnostics.json')];plan=json.loads((out/'plan.json').read_text());assert len(records)==len(plan['jobs']);valid=[r for r in records if r['split']=='validation' and r['status']=='complete' and r['base_metrics']['erased_pve_mm'] is not None];names=list(valid[0]['variants']);summary={'diagnostic_only':True,'test_split_accessed':False,'conditions':len(records),'validation_defined_erased_conditions':len(valid),'status_counts':{s:sum(r['status']==s for r in records) for s in set(r['status'] for r in records)},'aggregation':'Mean conditions per clip then clips per source, equal source bootstrap; descriptive single checkpoint','variants':{name:{'fixed_final':paired_summary(valid,name),'original_selector':paired_summary(valid,name,True)} for name in names},'gradient':{'median_cosine_self_erased':float(np.median([r['gradient']['cosine_self_erased'] for r in valid])),'negative_cosine_conditions':sum(r['gradient']['cosine_self_erased']<0 for r in valid),'components':{k:{'median_norm':float(np.median([r['gradient']['component'][k]['norm'] for r in valid])),'median_cosine_erased':float(np.median([r['gradient']['component'][k]['cosine_erased'] for r in valid if r['gradient']['component'][k]['cosine_erased'] is not None])) if any(r['gradient']['component'][k]['cosine_erased'] is not None for r in valid) else None} for k in ['mask','motion','keep','trust']}}}
 xs=np.array([r['gradient']['cosine_self_erased'] for r in valid]);ys=np.array([r['base_metrics']['erased_pve_mm']-r['variants']['self_lr1']['trace'][-1]['metrics']['erased_pve_mm'] for r in valid]);summary['gradient']['cosine_vs_gain_spearman_descriptive']=float(spearmanr(xs,ys).statistic)
 for name in names:
  rejected_good=accepted_bad=0
  for r in valid:
   v=r['variants'][name]
   if not v['trace']:continue
   baseline=r['base_metrics']['erased_pve_mm'];fixed=v['trace'][-1]['metrics']['erased_pve_mm'];chosen=v['selected_metrics']['erased_pve_mm'];rejected_good+=v['selected_step']==0 and fixed<baseline;accepted_bad+=v['selected_step']>0 and chosen>baseline
  summary['variants'][name]['selector_audit']={'fallback_despite_better_fixed_final':rejected_good,'accepted_but_erased_3d_worse':accepted_bad}
 d.write(out/'summary.json',summary)
 fig,ax=plt.subplots(2,2,figsize=(13,9));ax[0,0].scatter(xs,ys,c=['#1673b1' if r['band']=='lower' else '#bd6828' if r['band']=='upper' else '#628e42' for r in valid],alpha=.8);ax[0,0].axhline(0,color='gray',lw=1);ax[0,0].axvline(0,color='gray',lw=1);ax[0,0].set(xlabel='cos(g_self, g_erased3D), offline only',ylabel='Fixed step-3 gain (mm)',title='Self-supervision direction vs hidden recovery')
 chosen=['self_lr1','self_lr10','self_lr100','oracle_normmatched_lr1','oracle_normmatched_lr10'];g=[summary['variants'][n]['fixed_final']['equal_source_mean_gain_mm'] for n in chosen];ci=np.array([summary['variants'][n]['fixed_final']['source_bootstrap_95_ci_mm'] for n in chosen]);ax[0,1].bar(range(len(chosen)),g,color=['#3385c6']*3+['#b88b30']*2);ax[0,1].errorbar(range(len(chosen)),g,yerr=np.stack([np.array(g)-ci[:,0],ci[:,1]-np.array(g)]),fmt='none',color='black',capsize=3);ax[0,1].axhline(0,color='gray');ax[0,1].set_xticks(range(len(chosen)),['Self x1','Self x10','Self x100','3D diag x1','3D diag x10'],rotation=20);ax[0,1].set(ylabel='Equal-source mean gain (mm)',title='Same gradient-norm budget; 3D is diagnostic only')
 changes=[r['variants']['self_lr1']['trace'][-1]['metrics']['erased_change_mm'] for r in valid];ax[1,0].scatter(changes,ys,alpha=.7);ax[1,0].axhline(0,color='gray');ax[1,0].set(xlabel='Erased-region mean prediction change (mm)',ylabel='Gain (mm)',title='Output sensitivity is measurable')
 overlaps=[np.mean([s['part_histogram_overlap'] for s in r['coverage']['support']]) for r in valid];coverage=[r['coverage']['erased_fraction_within_interval'] for r in valid];ax[1,1].scatter(overlaps,ys,c=coverage,cmap='viridis',alpha=.8);ax[1,1].axhline(0,color='gray');ax[1,1].set(xlabel='Support vs erased part-histogram overlap',ylabel='Gain (mm)',title='Current support matching (descriptive)')
 fig.suptitle(f'Validation diagnostics: {len(valid)} conditions; one trained initialization',fontsize=14);fig.tight_layout();fig.savefig(out/'diagnostic_overview.png',dpi=180);plt.close(fig);print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',default=str(d.OUT));a=p.parse_args();main(Path(a.output_dir))
