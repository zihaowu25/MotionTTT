"""Publication-style static plots from sealed development analyses only."""
import json
import numpy as np
from .common import *

def export():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=OUT/'report/figures';folder.mkdir(parents=True,exist_ok=True)
    inputs=[];outputs=[]
    def save(fig,name):
        fig.tight_layout();path=folder/(name+'.png');fig.savefig(path,dpi=180);fig.savefig(folder/(name+'.pdf'));plt.close(fig);outputs.append({'path':str(path),'sha256':sha256_file(path)})
    path=OUT/'analysis/E2_development_screening.json'
    if path.exists():
        inputs.append(path);items=list(json.loads(path.read_text())['candidates'].items());fig,axes=plt.subplots(1,3,figsize=(13,4.4));y=np.arange(len(items));labels=[x[0] for x in items]
        for i,(key,v) in enumerate(items):
            low,high=v['ci95_mm'];axes[0].errorbar(v['gain_mm'],i,xerr=[[v['gain_mm']-low],[high-v['gain_mm']]],fmt='o',color='#177e89')
        axes[0].axvline(0,color='gray',lw=.8);axes[0].axvline(1,color='gray',ls='--',lw=.8);axes[0].set(yticks=y,yticklabels=labels,xlabel='Hidden gain vs M0 (mm)',title='Source-equal mean and 95% CI')
        axes[1].barh(y,[100*v['positive_fraction'] for _,v in items],color='#177e89');axes[1].axvline(70,color='gray',ls='--');axes[1].set(yticks=y,yticklabels=labels,xlabel='Sources improving (%)',xlim=(0,100),title='Consistency gate: 70%')
        axes[2].barh(y,[100*v['tail5mm_fraction_increase'] for _,v in items],color='#d65f4a');axes[2].axvline(2,color='gray',ls='--');axes[2].set(yticks=y,yticklabels=labels,xlabel='Tail increase (percentage points)',title='P(candidate worse than B0 by >5mm)')
        fig.suptitle('E2 development screening: 112 conditions, 31 sources, three basis seeds',fontsize=11);save(fig,'E2_capacity_and_risk')
    path=OUT/'analysis/E2_secondary_source_controls.json'
    if path.exists():
        inputs.append(path);items=list(json.loads(path.read_text())['paired'].items());fig,ax=plt.subplots(figsize=(9,4.3))
        for i,(key,v) in enumerate(items):
            low,high=v['ci95_mm'];ax.errorbar(v['gain_mm'],i,xerr=[[v['gain_mm']-low],[high-v['gain_mm']]],fmt='o',color='#177e89')
        ax.axvline(0,color='gray',lw=.8);ax.set(yticks=range(len(items)),yticklabels=[k.replace('_vs_',' vs ') for k,_ in items],xlabel='Source-equal paired gain (mm)',title='Update location/capacity after controlling calibrated learning rate');save(fig,'E2_controlled_increments')
    path=OUT/'analysis/E1_factorial.json'
    if path.exists():
        inputs.append(path);data=json.loads(path.read_text());fig,ax=plt.subplots(figsize=(9,4.3));keys=['part','duration','motion'];labels=['Same part vs other','Matched duration vs mixed durations','Near motion state vs far']
        for j,(track,color) in enumerate([('all_erased_targets','#177e89'),('target_count_balanced','#d65f4a')]):
            for i,key in enumerate(keys):
                v=data['effects'][track][key]['source_equal'];low,high=v['ci95'];ax.errorbar(v['mean'],i+(j-.5)*.15,xerr=[[v['mean']-low],[high-v['mean']]],fmt='o',color=color,label=track.replace('_',' ') if i==0 else None)
        ax.axvline(0,color='gray',lw=.8);ax.set(yticks=range(3),yticklabels=labels,xlabel='Source-equal factorial effect (mm); positive favors hypothesis',title=f"E1 known-mask mechanism: {data['strict_all_eight_all_three_seeds_conditions']} common conditions / 28 sources");ax.legend(fontsize=8);save(fig,'E1_controlled_support_effects')
    path=OUT/'analysis/offline_direction_summary.json'
    if path.exists():
        inputs.append(path);items=list(json.loads(path.read_text())['variants'].items());fig,axes=plt.subplots(1,2,figsize=(12,4.3));x=np.arange(len(items));axes[0].bar(x-.18,[v['source_equal_self_gain_mm'] for _,v in items],.36,label='Deployable self update');axes[0].bar(x+.18,[v['source_equal_oracle_direction_gain_mm'] for _,v in items],.36,label='Offline GT direction');axes[0].set(xticks=x,xticklabels=[k for k,_ in items],ylabel='Hidden gain vs B0 (mm)',title='GT read for direction diagnosis only');axes[0].legend(fontsize=8)
        axes[1].bar(x,[v['cosine_median'] for _,v in items],color='#177e89');axes[1].set(xticks=x,xticklabels=[k for k,_ in items],ylabel='Median gradient cosine',title='Self vs hidden-domain 3D gradient');fig.suptitle('31 sources; offline direction diagnostic is nondeployable, not a mathematical upper bound',fontsize=10);save(fig,'offline_direction_and_capacity')
    path=OUT/'strict_budget_diagnostics_v2/summary.json'
    if path.exists():
        inputs.append(path);items=list(json.loads(path.read_text())['variants'].items());fig,axes=plt.subplots(1,2,figsize=(12,4.3));x=np.arange(len(items))
        axes[0].bar(x-.18,[v['actual_self_gain_mm'] for _,v in items],.36,label='Actual self update');axes[0].bar(x+.18,[v['strict_GT_gain_mm'] for _,v in items],.36,label='Offline GT direction / same step budgets');axes[0].set(xticks=x,xticklabels=[k for k,_ in items],ylabel='Hidden gain vs B0 (mm)',title='Budgets fixed to the sealed self-update trajectory');axes[0].legend(fontsize=8)
        for i,(key,v) in enumerate(items):
            low,high=v['strict_minus_self_source_ci95_mm'];mean=v['strict_minus_self_gain_mm'];axes[1].errorbar(mean,i,xerr=[[mean-low],[high-mean]],fmt='o',color='#177e89')
        axes[1].axvline(0,color='gray',lw=.8);axes[1].set(yticks=x,yticklabels=[k for k,_ in items],xlabel='Direction-only gain over self (mm)',title='Source-equal paired 95% bootstrap CI')
        fig.suptitle('Offline GT diagnostic only; 31 sources; one distributed numerical failure retained as NA',fontsize=10);save(fig,'strict_budget_direction_diagnostic')
    path=OUT/'E3/final_selection.json'
    if path.exists():
        inputs.append(path);items=list(json.loads(path.read_text())['candidates'].items());items.sort(key=lambda kv:kv[1].get('gain_mm',-1e9));items=[(k,v) for k,v in items if 'gain_mm' in v];fig,axes=plt.subplots(1,2,figsize=(15,max(5,len(items)*.3)))
        for i,(key,v) in enumerate(items):
            low,high=v['ci95_mm'];color='#177e89' if v['eligible'] else '#666666';axes[0].errorbar(v['gain_mm'],i,xerr=[[v['gain_mm']-low],[high-v['gain_mm']]],fmt='o',color=color)
            axes[1].scatter(v.get('isolated_median_seconds') or np.nan,v['gain_mm'],s=35,color=color)
            axes[1].annotate(str(i+1),(v.get('isolated_median_seconds') or np.nan,v['gain_mm']),xytext=(4,4 if i%2 else -10),textcoords='offset points',fontsize=8)
        axes[0].axvline(0,color='gray',lw=.8);axes[0].set(yticks=range(len(items)),yticklabels=[str(i+1)+'. '+k.replace('E2_','') for i,(k,_) in enumerate(items)],xlabel='Hidden gain vs M0 (mm)',title='Fixed last-step output; source bootstrap 95% CI')
        axes[1].set(xlabel='Isolated cached-generation seconds',ylabel='Hidden gain vs M0 (mm)',title='RGB/support reconstruction cost excluded');save(fig,'E3_quality_and_cached_cost')
    write(folder/'manifest.json',{'inputs':[{'path':str(p),'sha256':sha256_file(p)} for p in inputs],'outputs':outputs,'module_sha256':sha256_file(Path(__file__)),'development_not_unseen_test':True,'actual_image_inspection':False});return outputs
