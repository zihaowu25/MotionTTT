"""Complete paired controls with clip-averaged, source-clustered comparisons."""
from pathlib import Path
import argparse,json,collections,statistics,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.data.manifests import sha256_file
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1')
CONTROLS=['frozen','warmup_static','warmup_ttt','meta_static','meta_ttt']
METRICS=['erased_region_centered_pve_mm','outside_erased_region_centered_pve_mm','centered_mpjpe_mm','relative_root_error_mm','root_error_mm']
def summarize(out,split,lookup,banks):
 rows=[json.loads(p.read_text()) for p in sorted((out/'acceptance'/split).glob('*/*/metrics.json'))];expected={b['task_id'] for b in banks if b['split']==split};pairs={(r['task_id'],r['control']):r for r in rows}
 if len(pairs)!=len(rows) or set(pairs)!={(t,c) for t in expected for c in CONTROLS}:raise ValueError('Incomplete or duplicate evaluation controls: '+split)
 controls={}
 for c in CONTROLS:
  q=[pairs[t,c] for t in sorted(expected)];adapt=[r['adaptation'] for r in q if r['adaptation']]
  controls[c]={m:statistics.mean(values) if (values:=[r['metrics'].get(m) for r in q if r['metrics'].get(m) is not None]) else None for m in METRICS}
  controls[c].update(cases=len(q),zero_erased_region_conditions=sum(r['metrics']['erased_region_points']==0 for r in q),adaptation_selected=sum(a['selected_step']>0 for a in adapt),fallbacks=sum(a['fallback'] for a in adapt),mean_cached_inference_seconds=statistics.mean(r['seconds'] for r in q))
 comparisons={}
 for base,updated in [('frozen','meta_static'),('frozen','meta_ttt'),('meta_static','meta_ttt'),('warmup_static','meta_static')]:
  detail=[];by_clip=collections.defaultdict(list)
  for t in sorted(expected):
   a,b=pairs[t,base],pairs[t,updated];left=a['metrics']['erased_region_centered_pve_mm'];right=b['metrics']['erased_region_centered_pve_mm']
   if left is None or right is None:continue
   gain=left-right;by_clip[b['clip_id']].append(gain);detail.append({'task_id':t,'clip_id':b['clip_id'],'gain_mm':gain})
  clip_means={k:float(np.mean(v)) for k,v in by_clip.items()};clusters=collections.defaultdict(list)
  for k,v in clip_means.items():clusters[lookup[k]['source_group']].append(v)
  totals=np.array([sum(v) for v in clusters.values()]);sizes=np.array([len(v) for v in clusters.values()]);interval=None
  if len(clusters)>=2:
   rng=np.random.default_rng(20261004);ids=rng.integers(0,len(clusters),(10000,len(clusters)));boot=totals[ids].sum(1)/sizes[ids].sum(1);interval=np.quantile(boot,[.025,.975]).tolist()
  comparisons[base+'__'+updated]={'baseline':base,'updated':updated,'condition_mean_gain_mm':float(np.mean([r['gain_mm'] for r in detail])) if detail else None,'clip_mean_gain_mm':float(np.mean(list(clip_means.values()))) if clip_means else None,'condition_wins':sum(r['gain_mm']>1e-6 for r in detail),'condition_losses':sum(r['gain_mm']<-1e-6 for r in detail),'compared_clips':len(clip_means),'source_connected_clusters':len(clusters),'cluster_bootstrap_95_interval_mm':interval,'details':detail}
 result={'split':split,'outputs':len(rows),'conditions':len(expected),'source_clips':len({b['clip_id'] for b in banks if b['split']==split}),'controls':controls,'paired':comparisons,'labels_used_only_for_exported_prediction_evaluation':True,'formal_benchmark':False,'unknown_camera_protocol':False,'natural_occlusion_visibility_verified':False,'timing_excludes':'RGB extraction and frozen proposal bank preparation'}
 (out/'acceptance'/split/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--wandb',action='store_true');p.add_argument('--meta-checkpoint');a=p.parse_args();out=Path(a.run_root);lookup={r['clip_id']:r for r in [json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()]};banks=json.loads((ROOT/'assets/preparation/formal_recovery_v1/episode_bank.json').read_text());results={s:summarize(out,s,lookup,banks) for s in ['validation','test']}
 report={'dataset_manifest_sha256':sha256_file(DATA/'manifests/clips.jsonl'),'warmup_checkpoint_sha256':sha256_file(out/'warmup8/checkpoint.pt'),'meta_checkpoint_sha256':sha256_file(Path(a.meta_checkpoint) if a.meta_checkpoint else out/'meta8/checkpoint.pt'),'results':results,'training_complete':True,'qualitative_review_completed':False,'formal_benchmark':False,'method_benefit_claimed':False}
 (out/'closed_loop_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({s:{'outputs':r['outputs'],'controls':r['controls'],'paired':{k:{x:v[x] for x in ['clip_mean_gain_mm','source_connected_clusters','cluster_bootstrap_95_interval_mm']} for k,v in r['paired'].items()}} for s,r in results.items()},indent=2))
 if a.wandb:
  import wandb
  run=wandb.init(project='MotionTTT',entity='zihao-wu',id=out.name+'_evaluation',resume='allow',dir=str(out))
  for split,result in results.items():
   for control,metrics in result['controls'].items():
    for metric,value in metrics.items():
     if isinstance(value,(int,float)):run.summary[split+'/'+control+'/'+metric]=value
   for comparison,metrics in result['paired'].items():
    run.summary[split+'/'+comparison+'/clip_mean_gain_mm']=metrics['clip_mean_gain_mm']
  run.summary['dataset_manifest_sha256']=report['dataset_manifest_sha256'];run.summary['formal_benchmark']=False;run.summary['qualitative_review_completed']=False;run.finish()
if __name__=='__main__':main()
