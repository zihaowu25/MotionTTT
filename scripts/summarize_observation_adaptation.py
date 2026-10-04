"""Equal-source E1/E2 paired summaries and integrity validation."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from prepare_observation_adaptation import OUT
from motionttt.runtime import sha256_file

def paired(records,name,region='erased',predicate=lambda r:True):
 groups={};values=[];changes=[];dur=[];cos=[];visible=[]
 for r in records:
  if not predicate(r):continue
  v=r['variants'][name];base=r['base_metrics'][region+'_pve_mm'];final=v['final_metrics'][region+'_pve_mm']
  if base is None or final is None:continue
  gain=base-final;groups.setdefault(r['source_group'],[]).append(gain);values.append(gain);changes.append(v['trace'][-1]['rms_change_mm']);dur.append(v['update_seconds']);visible.append(r['base_metrics']['O_pve_mm']-v['final_metrics']['O_pve_mm'])
  if v['initial_cosine_erased_3d'] is not None:cos.append(v['initial_cosine_erased_3d'])
 a=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261004);ci=np.quantile(a[rng.integers(len(a),size=(10000,len(a)))].mean(1),[.025,.975]).tolist() if len(a) else None
 return {'conditions':len(values),'sources':len(a),'mean_gain_mm':float(a.mean()) if len(a) else None,'source_bootstrap_95_ci_mm':ci,'positive':sum(v>0 for v in values),'negative':sum(v<0 for v in values),'median_actual_rms_change_mm':float(np.median(changes)) if changes else None,'median_update_seconds':float(np.median(dur)) if dur else None,'median_initial_gradient_cosine':float(np.median(cos)) if cos else None,'negative_initial_gradient_cosines':sum(c<0 for c in cos),'mean_visible_gain_mm':float(np.mean(visible)) if visible else None}

def main():
 index=json.loads((OUT/'episode_index.json').read_text());records=[json.loads((OUT/'cases'/r['job']['id']/'diagnostics.json').read_text()) for r in index];coverage=json.loads((OUT/'visual_audit/coverage.json').read_text());cp={c['condition_id']:c for c in coverage};val=[r for r in records if r['split']=='validation'];train=[r for r in records if r['split']=='train'];names=list(records[0]['variants']);files=0
 for r in records:
  assert r['status']=='complete' and set(r['variants'])==set(names)
  for v in r['variants'].values():
   assert len(v['trace'])==v['steps'] and v['final_metrics']['max_root_change_mm']==0
   if v['budget_mm']>0:assert v['trace'][-1]['rms_change_mm']<=v['budget_mm']*1.0011
  for path in (OUT/'cases'/r['condition_id']).glob('*.npz'):
   with np.load(path,allow_pickle=False) as z:
    for key in z.files:
     if z[key].dtype.kind=='f':assert np.isfinite(z[key]).all(),(path,key)
   files+=1
 result={'status':'complete','diagnostic_only':True,'test_accessed':False,'cases':len(records),'validation_conditions':len(val),'train_conditions':len(train),'prediction_npz_checked':files,'same_root_verified':True,'checkpoint_sha256':sha256_file(d.CKPT),'teacher_thresholds':json.loads((OUT/'teacher_thresholds.json').read_text()),'aggregation':'Mean conditions per source, equal-source bootstrap; one checkpoint; exploratory diagnostics','variants':{n:{'validation_all':paired(val,n),'validation_pure80':paired(val,n,predicate=lambda r:cp[r['condition_id']]['target_purity']>=.8),'validation_mixed':paired(val,n,predicate=lambda r:cp[r['condition_id']]['target_purity']<.8),'validation_leg':paired(val,n,predicate=lambda r:r['part']=='leg'),'validation_arm':paired(val,n,predicate=lambda r:r['part']=='arm'),'validation_H':paired(val,n,'H'),'train_all':paired(train,n)} for n in names},'coverage':{part:{'conditions':sum(c['part']==part for c in coverage),'median_purity':float(np.median([c['target_purity'] for c in coverage if c['part']==part])),'median_target_coverage':float(np.median([c['target_coverage'] for c in coverage if c['part']==part])),'pure80_conditions':sum(c['part']==part and c['target_purity']>=.8 for c in coverage)} for part in ('leg','arm')},'teacher':{'validation_raw_S_error_mm':float(np.mean([r['teacher']['raw_S_error_mm'] for r in val])),'validation_filtered_S_error_mm':float(np.mean([r['teacher']['filtered_S_error_mm'] for r in val if r['teacher']['filtered_S_error_mm'] is not None])),'retained_fraction':sum(r['teacher']['filtered_points'] for r in val)/sum(r['teacher']['unfiltered_points'] for r in val)}}
 d.write(OUT/'summary.json',result)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(15,5))
 for name in ('visible_state','visible_weights','recovery_2d','pseudo_unfiltered','pseudo_filtered','GT_S3D','GT_H3D'):
  keys=[f'{name}_3steps_{b:g}mm' for b in (.1,1.,5.)];yy=[result['variants'][k]['validation_all']['mean_gain_mm'] for k in keys];axes[0].plot([.1,1,5],yy,marker='o',label=name);xx=[result['variants'][k]['validation_all']['median_update_seconds'] for k in keys];axes[1].plot(xx,yy,marker='o',label=name)
 axes[0].set(xscale='log',xlabel='Declared RMS output-change budget (mm)',ylabel='Erased-region PVE gain over static (mm)');axes[1].set(xlabel='Cached update time (s)',ylabel='PVE gain (mm)')
 for ax in axes:ax.axhline(0,color='gray',lw=1);ax.legend(fontsize=8)
 fig.suptitle('Fixed-checkpoint diagnostics; GT controls are NOT deployable TTT');fig.tight_layout();fig.savefig(OUT/'diagnostic_overview.png',dpi=160);plt.close(fig)
 for k in names:
  x=result['variants'][k]['validation_all'];print(k,x['mean_gain_mm'],x['source_bootstrap_95_ci_mm'],x['median_actual_rms_change_mm'])
if __name__=='__main__':main()
