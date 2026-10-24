"""Separate label-free deployment and full-mesh evaluation for coverage/loss v3."""
import argparse,json,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import torch,numpy as np
import gem_constraints_short as exp
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure
from gem_ttt_diagnosis import save_prediction,score
OUT=exp.OUT

def infer(variant,checkpoint,rank,workers):
 rt.precision();rt.verify_seal();plan=exp.read(OUT/'plan.json');assert rt.sha(ROOT/'scripts/gem_constraints_short.py')==plan['script_sha']
 path=OUT/'training'/variant/(checkpoint+'.pt');receipt=exp.read(path.with_suffix('.complete.json'));assert rt.sha(path)==receipt['sha256']
 state=torch.load(path,map_location='cpu',weights_only=False);assert state['binding']['plan_sha']==rt.sha(OUT/'plan.json')
 adapter=exp.Adapter(rt.config(),exp.VARIANTS[variant][0]);adapter.basis=state['basis'].cuda();cfg=exp.read(rt.OUT/'protocol/online.json')
 name=variant+'_'+checkpoint;bind=dict(checkpoint_sha=receipt['sha256'],checkpoint_cursor=state['cursor'],checkpoint_updates=state['updates'],plan_sha=rt.sha(OUT/'plan.json'),source_sha=rt.sha(Path(__file__)))
 with forbid_labels():
  for row in [r for r in rt.rows('development') if r['job']['id'] in exp.read(OUT/'plan.json')['evaluation_ids']][rank::workers]:
   ident=row['job']['id'];dest=OUT/'inference'/name/(ident+'.json')
   if dest.exists():
    prior=dict(exp.read(dest)['binding']);current=dict(bind);old_source=prior.pop('source_sha');current.pop('source_sha');assert prior==current and old_source in [bind['source_sha'],'ce1fe1491865315aa6f63084c0921fad3ff80186c88913049cf844a11c50a6b1'];continue
   ep,inp=rt.load_episode(row);common=dict(id=ident,source=row['job']['source_group'],binding=bind,labels_read=False,name=name)
   if ep is None:rt.write(dest,dict(**common,status='input_failure'));continue
   start=time.monotonic();failure=None;trace=[]
   try:
    w,trace=adapt_episode(adapter,ep,cfg)
    with torch.no_grad():pred=adapter.reconstruct(ep['final'],w)
    if not all(torch.isfinite(x).all() for x in pred['parameters'].values()):raise AdaptationFailure('Nonfinite prediction')
   except AdaptationFailure as exc:
    failure=str(exc)
    with torch.no_grad():pred=adapter.reconstruct(ep['final'],None)
   with np.load(rt.OUT/'predictions/g0'/ident/'body.npz') as z:
    canonical=z['root_world'].copy();root_delta=float(np.abs(pred['root_world'].cpu().numpy()-canonical).max());assert root_delta<=1e-6
    pred['root_world']=torch.from_numpy(canonical).to(pred['root_world'].device)
   common['root_serialization_roundoff_m']=root_delta
   result=save_prediction(OUT/'predictions'/name/ident,pred,ep,cfg,inp)
   rt.write(dest,dict(**common,status='complete',fallback=failure,trace=trace,prediction=result,seconds=time.monotonic()-start))
 adapter.close();rt.write(OUT/'workers'/f'infer_{name}_{rank}.json',dict(complete=True,binding=bind))

def evaluate(variant,checkpoint,rank,workers):
 from motionttt.experiments.gem.offline import Geometry,Labels
 from motionttt.experiments.gem.evaluation import body_model
 rt.precision();geometry=Geometry();labels=Labels(geometry);body=body_model();name=variant+'_'+checkpoint
 for row in [r for r in rt.rows('development') if r['job']['id'] in exp.read(OUT/'plan.json')['evaluation_ids']][rank::workers]:
  ident=row['job']['id'];dest=OUT/'evaluation'/name/(ident+'.json')
  if dest.exists():continue
  rec=exp.read(OUT/'inference'/name/(ident+'.json'));assert not rec['labels_read']
  if rec['status']!='complete':rt.write(dest,rec);continue
  ep,_=rt.load_episode(row);label=labels.load(row,ep,full=True);path=OUT/'predictions'/name/ident/'body.npz';assert rt.sha(path)==rec['prediction']['prediction_sha256']
  with np.load(path) as z:
   assert np.array_equal(z['frame_ids'],ep['frame_ids'].numpy())
   params={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
  with torch.no_grad():
   v=body(**params).vertices;T=ep['final']['T_camera_from_world'].cuda();v=torch.einsum('tnc,tcd->tnd',v-T[:,None,:3,3],T[:,:3,:3]);rec['metrics']=score(dict(vertices_world=v),label,geometry,ep,row)
  rec['baseline']={k.removeprefix('full_'):v for k,v in exp.read(rt.OUT/'evaluation/g0'/(ident+'.json'))['metrics'].items() if k.startswith('full_')};rec['labels_loaded_for_offline_evaluation']=True;rt.write(dest,rec)
 rt.write(OUT/'workers'/f'evaluate_{name}_{rank}.json',dict(complete=True))

def summarize():
 result={};keys=['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s']
 for folder in sorted((OUT/'evaluation').iterdir()):
  records=[exp.read(p) for p in folder.glob('*.json')];assert len(records)==len(exp.read(OUT/'plan.json')['evaluation_ids'])
  groups={};fails=0;fallback=0
  for r in records:
   if r['status']!='complete':fails+=1;continue
   fallback+=r['fallback'] is not None;groups.setdefault(r['source'],[]).append(r)
  stats={};rng=np.random.default_rng(20261024)
  for k in keys:
   vals=np.array([np.mean([r['metrics'][k] for r in rs if r['metrics'][k] is not None]) for rs in groups.values()]);gain=np.array([np.mean([r['baseline'][k]-r['metrics'][k] for r in rs if r['metrics'][k] is not None]) for rs in groups.values()]);boot=gain[rng.integers(len(gain),size=(10000,len(gain)))].mean(1)
   c=np.array([r['baseline'][k]-r['metrics'][k] for rs in groups.values() for r in rs if r['metrics'][k] is not None]);stats[k]=dict(mean=float(vals.mean()),gain=float(gain.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),source_win=float((gain>.001).mean()),condition_win=float((c>.001).mean()),degradation_over5=float((c< -5).mean()),degradation_p95=float(np.percentile(-c,95)))
  result[folder.name]=dict(metrics=stats,input_failures=fails,fallback=fallback,sources=len(groups),conditions=len(records))
 rt.write(OUT/'summary.json',dict(results=result,development_observed=True,plan_sha=rt.sha(OUT/'plan.json')))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['infer','evaluate','summarize']);p.add_argument('--variant',choices=exp.VARIANTS,default='coverage_original');p.add_argument('--checkpoint',default='final');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 summarize() if a.action=='summarize' else globals()[a.action](a.variant,a.checkpoint,a.rank,a.workers)
