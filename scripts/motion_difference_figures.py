"""Static scientific summary plots from sealed evaluation files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from motionttt.motion_evidence.runtime import OUT,plan
from motionttt.expansion.common import write,sha256_file

def make():
    plan();dest=OUT/'figures';dest.mkdir(exist_ok=True);paired=json.loads((OUT/'evaluation/development/paired_basis_controls.json').read_text())['comparisons'];keys=['delta_sgd_vs_uv_pairs_sgd','delta_clip_vs_uv_pairs_clip'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,field,title in zip(axes,['hidden_pve_mm','velocity_error_mm_s'],['Hidden surface PVE gain (mm)','Whole-clip velocity gain (mm/s)']):
        means=[paired[k][field]['gain'] for k in keys];cis=[paired[k][field]['ci95'] for k in keys];errs=np.array([[means[i]-cis[i][0],cis[i][1]-means[i]] for i in range(2)]).T;ax.errorbar(means,range(2),xerr=errs,fmt='o',capsize=4,color='#3577a8');ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(2),['SGD','Clip']);ax.set_xlabel(title);ax.set_title('Delta versus matched UV endpoints');ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(dest/'paired_quality.png',dpi=180);plt.close(fig)
    diagnostics=json.loads((OUT/'offline_directions/summary.json').read_text())['modes'];modes=['uv','uv_pairs','delta','accurate_support_delta','accurate_support_pose'];fig,ax=plt.subplots(figsize=(9,4));xs=np.arange(len(modes));ax.bar(xs-.18,[diagnostics[m]['hidden_pose']['median'] for m in modes],.36,label='Hidden pose');ax.bar(xs+.18,[diagnostics[m]['hidden_velocity']['median'] for m in modes],.36,label='Hidden velocity');ax.set_xticks(xs,['UV','UV endpoints','Teacher delta','GT delta*','GT pose*']);ax.axhline(0,color='gray',lw=1);ax.set_ylabel('Median gradient cosine');ax.set_title('Same full 50-step chain; *offline labels only');ax.legend();fig.tight_layout();fig.savefig(dest/'direction_cosines.png',dpi=180);plt.close(fig)
    write(dest/'export.json',{'source_sha256':sha256_file(Path(__file__)),'plan_sha256':sha256_file(OUT/'plan.json'),'images':[{'path':str(f),'sha256':sha256_file(f)} for f in sorted(dest.glob('*.png'))]})
