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
    path=OUT/'E3/final_selection.json'
    if path.exists():
        inputs.append(path);items=list(json.loads(path.read_text())['candidates'].items());items.sort(key=lambda kv:kv[1].get('gain_mm',-1e9));items=[(k,v) for k,v in items if 'gain_mm' in v];fig,axes=plt.subplots(1,2,figsize=(15,max(5,len(items)*.3)))
        for i,(key,v) in enumerate(items):
            low,high=v['ci95_mm'];color='#177e89' if v['eligible'] else '#666666';axes[0].errorbar(v['gain_mm'],i,xerr=[[v['gain_mm']-low],[high-v['gain_mm']]],fmt='o',color=color)
            axes[1].scatter(v.get('isolated_median_seconds') or np.nan,v['gain_mm'],s=35,color=color)
            axes[1].annotate(key.replace('E2_',''),(v.get('isolated_median_seconds') or np.nan,v['gain_mm']),fontsize=6)
        axes[0].axvline(0,color='gray',lw=.8);axes[0].set(yticks=range(len(items)),yticklabels=[k.replace('E2_','') for k,_ in items],xlabel='Hidden gain vs M0 (mm)',title='Fixed last-step output; source bootstrap 95% CI')
        axes[1].set(xlabel='Isolated cached-generation seconds',ylabel='Hidden gain vs M0 (mm)',title='RGB/support reconstruction cost excluded');save(fig,'E3_quality_and_cached_cost')
    write(folder/'manifest.json',{'inputs':[{'path':str(p),'sha256':sha256_file(p)} for p in inputs],'outputs':outputs,'module_sha256':sha256_file(Path(__file__)),'development_not_unseen_test':True,'actual_image_inspection':False});return outputs
