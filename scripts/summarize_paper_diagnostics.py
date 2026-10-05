"""Source-equal development summaries and scientific mechanism plots."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from diagnose_paper_ttt import DEST,selection
from prepare_paper_ttt import OUT,write
from motionttt.runtime import sha256_file
rows=selection('development');records=[json.loads((DEST/'cases'/(r['job']['id']+'.json')).read_text()) for r in rows];assert all(r['complete'] for r in records)
summary={};counts={};alignment={}
for record in records:
 base=record['baseline_hidden_pve_mm']
 for experiment in ['E2','E4']:
  for item in record[experiment]:
   if experiment=='E2':key=json.dumps([item['mode'],*item['nuisance']]);value=item.get('raw_hidden_pve_mm');cos=item.get('gradient_cosine_3D')
   else:key=json.dumps([item['variant'],item['normalization']]);value=item.get('hidden_pve_mm');cos=None
   label=experiment+':'+key;counts.setdefault(label,{'total':0,'fallback':0,'metric_NA':0});counts[label]['total']+=1;counts[label]['fallback']+=item['status']=='fallback';counts[label]['metric_NA']+=value is None or base is None
   if value is not None and base is not None:summary.setdefault(label,{}).setdefault(record['source_group'],[]).append(base-value)
   if cos is not None:alignment.setdefault(label,{}).setdefault(record['source_group'],[]).append(cos)
results={}
for key,groups in summary.items():
 values=np.array([np.mean(x) for _,x in sorted(groups.items())]);rng=np.random.default_rng(20261005);ci=np.quantile(rng.choice(values,(10000,len(values))).mean(1),[.025,.975]);results[key]={'gain_mm':float(values.mean()),'bootstrap95':ci.tolist(),'sources':len(values),'condition_counts':counts[key],'gradient_cosine_3D_source_mean':float(np.mean([np.mean(v) for v in alignment.get(key,{}).values()])) if key in alignment else None}
write(DEST/'summary.json',{'development_only':True,'formal_ranking':False,'cases':len(records),'unavailable_conditions':sum(r.get('input_unavailable',False) for r in records),'input_index_sha256':sha256_file(OUT/'episode_index.json'),'results':results,'counts_including_all_NA':counts,'known_missing_protocol_items':['same/opposite support physical frontend banks','fixed duration vs matched duration frontend banks','historical auxiliary C frontend banks','real data, estimated camera, long videos, second backbone']})
fig,axes=plt.subplots(1,2,figsize=(13,4.5))
for mode,color in [('full2d','#b43c3c'),('translation','#3182bd'),('similarity','#269456')]:
 xs=[];ys=[]
 for shift in [0,.02,.05,.10]:
  key='E2:'+json.dumps([mode,'identity' if shift==0 else 'shift',shift,False]);entry=results.get(key)
  if entry is not None:xs.append(shift);ys.append(entry['gradient_cosine_3D_source_mean'])
 if xs:axes[0].plot(xs,ys,'o-',label=mode,color=color)
axes[0].axhline(0,color='gray',lw=.7);axes[0].set(xlabel='Static image translation (image fraction)',ylabel='Self / 3D gradient cosine',title='Offline development gradient direction');axes[0].legend()
items=[(k,v) for k,v in results.items() if k.startswith('E4:') and json.loads(k[3:])[1]=='raw'];names=[json.loads(k[3:])[0] for k,_ in items];means=np.array([v['gain_mm'] for _,v in items]);ci=np.array([v['bootstrap95'] for _,v in items]);axes[1].bar(range(len(items)),means,color='#3182bd');axes[1].errorbar(range(len(items)),means,yerr=np.maximum(np.stack([means-ci[:,0],ci[:,1]-means]),0),fmt='none',color='black',capsize=3);axes[1].set_xticks(range(len(items)),names,rotation=35,ha='right');axes[1].axhline(0,color='gray',lw=.7);axes[1].set(ylabel='Hidden surface gain vs frozen (mm)',title='Capacity / evidence / sampling path')
fig.tight_layout();fig.savefig(DEST/'mechanism.png',dpi=180);fig.savefig(DEST/'mechanism.pdf');print('mechanism summary complete',len(records),flush=True)
