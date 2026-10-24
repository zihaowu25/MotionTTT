"""Source-paired tests and publication-style diagnostic plots for the locked run."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gem_stability_confirmation as exp

def main():
    p=exp.bound_plan();summary=exp.read(exp.OUT/'summary.json');rec=summary['paired_records'];ids=summary['valid_ids'];out=exp.OUT/'analysis';out.mkdir(exist_ok=True)
    groups={}
    for i in ids:groups.setdefault(rec[i]['G0']['source'],[]).append(i)
    contrasts=[('fixed_capw','G0'),('fixed_capw','old_fixed'),('meta_capw','fixed_capw')]
    tests=[];rng=np.random.default_rng(20261024)
    for candidate,reference in contrasts:
        g=np.array([np.mean([rec[i][reference]['metrics']['pve_h_mm']-rec[i][candidate]['metrics']['pve_h_mm'] for i in group]) for _,group in sorted(groups.items())])
        perm=(rng.choice([-1.,1.],size=(100000,len(g)))*g).mean(1)
        pv=float((1+np.sum(np.abs(perm)>=abs(g.mean())))/(1+len(perm)))
        tests.append(dict(candidate=candidate,reference=reference,source_equal_hidden_gain_mm=float(g.mean()),p_sign_permutation_two_sided=pv))
    order=np.argsort([t['p_sign_permutation_two_sided'] for t in tests]);running=0.
    for rank,index in enumerate(order):
        running=max(running,min(1.,(len(order)-rank)*tests[index]['p_sign_permutation_two_sided']));tests[index]['p_holm']=running
    exp.rt.write(out/'paired_tests.json',dict(primary_comparisons=tests,permutations=100000,plan_sha=exp.rt.sha(exp.OUT/'plan.json')))
    names=list(exp.CONFIGS);labels=['Fixed + Visible','Fixed + Cap','Meta + Visible','Meta + Cap'];colors=['#2274A5','#40A38D','#A066C2','#DE8E35']
    fig,axes=plt.subplots(1,3,figsize=(14,4.1))
    for n,label,c in zip(names,labels,colors):
        x=np.array([rec[i][n]['metrics']['pve_h_mm']-rec[i]['G0']['metrics']['pve_h_mm'] for i in ids])
        y=np.array([rec[i][n]['metrics']['pve_clear_mm']-rec[i]['G0']['metrics']['pve_clear_mm'] for i in ids])
        axes[0].scatter(x,y,s=15,alpha=.55,label=label,color=c)
        for metric,ax in [('pve_h_mm',axes[1]),('pve_clear_mm',axes[2])]:
            changes=np.sort([rec[i][n]['metrics'][metric]-rec[i]['G0']['metrics'][metric] for i in ids]);ax.plot(changes,np.arange(1,len(changes)+1)/len(changes),label=label,color=c)
    axes[0].axhline(0,color='gray',lw=.7);axes[0].axvline(0,color='gray',lw=.7)
    axes[0].set(xlabel='Hidden PVE change vs G0 (mm)',ylabel='Visible PVE change vs G0 (mm)',title='Per-condition trade-off (lower is better)')
    for ax,title in zip(axes[1:],['Hidden degradation distribution','Visible degradation distribution']):
        ax.axvline(0,color='gray',lw=.7);ax.axvline(5,color='gray',ls='--',lw=.7);ax.set(xlabel='PVE change vs G0 (mm)',ylabel='Empirical CDF',title=title)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'quality_and_tail.png',dpi=180);fig.savefig(out/'quality_and_tail.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for offset,(name,label,c) in enumerate(zip(names,labels,colors)):
        values=[np.mean([rec[i]['G0']['metrics']['pve_h_mm']-rec[i][name]['metrics']['pve_h_mm'] for i in group]) for _,group in sorted(groups.items())]
        ax.plot(np.arange(len(values)),values,marker='o',ms=3,lw=.8,label=label,color=c)
    ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Source group (fixed sorted order)',ylabel='Hidden PVE gain vs G0 (mm)',title='Observed development: source-specific gains');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'source_gains.png',dpi=180);fig.savefig(out/'source_gains.pdf');plt.close(fig)
    print(json.dumps(tests),flush=True)
if __name__=='__main__':main()
