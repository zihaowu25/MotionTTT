"""Predeclared 24-condition inference-only Cap sensitivity, separate from main table."""
import argparse,json,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np,torch
import gem_meta_budget as exp
from gem_tail_controls import adapt_capped
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import AdaptationFailure
from gem_ttt_diagnosis import save_prediction,score
rt=exp.rt;OUT=exp.OUT/'cap24';METHODS=['fixed_visible','H_s11_n64','HV_s11_n64',*exp.JOBS]
def plan():
 p=exp.bound();ids=exp.read(exp.OLD/'plan.json')['evaluation_ids'];tau=exp.read(exp.REFERENCE/'plan.json')['cap_weight_norm']
 value=dict(main_plan_sha=rt.sha(exp.OUT/'plan.json'),source_sha=rt.sha(__file__),evaluation_ids=ids,
  methods=METHODS,tau=tau,selection='Same 24 observed diagnostic conditions sealed in historical plan before these results',
  meaning='Inference-only Cap, not Meta training through the projection; main all224 table remains ordinary SGD')
 if (OUT/'plan.json').exists():assert exp.read(OUT/'plan.json')==value
 else:rt.write(OUT/'plan.json',value)

def infer(name,rank,workers):
 p=exp.read(OUT/'plan.json');assert p['source_sha']==rt.sha(__file__);exp.bound();rt.precision()
 a=exp.old.Adapter(rt.config(),1.);cp=exp.checkpoint(name)
 if cp:
  r=exp.read(cp.with_suffix('.complete.json'));assert r['sha256']==rt.sha(cp)
  a.basis=torch.load(cp,map_location='cpu',weights_only=False)['basis'].cuda()
 cfg=exp.read(rt.OUT/'protocol/online.json');binding=dict(plan_sha=rt.sha(OUT/'plan.json'),checkpoint_sha=rt.sha(cp) if cp else None,name=name)
 rows=[r for r in rt.rows('development') if r['job']['id'] in p['evaluation_ids']]
 with forbid_labels():
  for row in rows[rank::workers]:
   ident=row['job']['id'];dest=OUT/'inference'/name/(ident+'.json')
   if dest.exists():
    rec=exp.read(dest);assert rec['binding']==binding
    if rec['status']=='complete':assert rec['prediction']['prediction_sha256']==rt.sha(OUT/'predictions'/name/ident/'body.npz')
    continue
   ep,inp=rt.load_episode(row);common=dict(id=ident,source=row['job']['source_group'],binding=binding,name=name,labels_read=False)
   if ep is None:rt.write(dest,dict(**common,status='input_failure'));continue
   failure=None;trace=[];start=time.monotonic()
   try:
    if not ep['supports']:raise AdaptationFailure('No reliable supports')
    w,trace=adapt_capped(a,ep,cfg,p['tau'])
    with torch.no_grad():pred=a.reconstruct(ep['final'],w)
    if not all(torch.isfinite(v).all() for v in pred['parameters'].values()):raise AdaptationFailure('Nonfinite output')
   except AdaptationFailure as exc:
    failure=str(exc)
    with torch.no_grad():pred=a.reconstruct(ep['final'],None)
   with np.load(rt.OUT/'predictions/g0'/ident/'body.npz') as z:
    root=z['root_world'].copy();assert np.abs(pred['root_world'].cpu().numpy()-root).max()<=1e-6
   pred['root_world']=torch.from_numpy(root).to(pred['root_world'].device)
   saved=save_prediction(OUT/'predictions'/name/ident,pred,ep,cfg,inp)
   rt.write(dest,dict(**common,status='complete',fallback=failure,trace=trace,prediction=saved,seconds=time.monotonic()-start))
 a.close()

def evaluate(name,rank,workers):
 from motionttt.experiments.gem.offline import Geometry,Labels
 from motionttt.experiments.gem.evaluation import body_model
 p=exp.read(OUT/'plan.json');rt.precision();g=Geometry();labels=Labels(g);body=body_model()
 rows=[r for r in rt.rows('development') if r['job']['id'] in p['evaluation_ids']]
 for row in rows[rank::workers]:
  ident=row['job']['id'];dest=OUT/'evaluation'/name/(ident+'.json')
  if dest.exists():continue
  r=exp.read(OUT/'inference'/name/(ident+'.json'));assert r['labels_read'] is False
  if r['status']!='complete':rt.write(dest,r);continue
  ep,_=rt.load_episode(row);lab=labels.load(row,ep,full=True);path=OUT/'predictions'/name/ident/'body.npz'
  assert rt.sha(path)==r['prediction']['prediction_sha256']
  with np.load(path) as z:params={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
  with torch.no_grad():
   v=body(**params).vertices;T=ep['final']['T_camera_from_world'].cuda();v=torch.einsum('tnc,tcd->tnd',v-T[:,None,:3,3],T[:,:3,:3])
   r['metrics']=score(dict(vertices_world=v),lab,g,ep,row)
  rt.write(dest,r)

def summarize():
 p=exp.read(OUT/'plan.json');results={};rng=np.random.default_rng(20261024)
 for name in METHODS:
  rs=[exp.read(OUT/'evaluation'/name/(i+'.json')) for i in p['evaluation_ids']];groups={}
  for r in rs:
   if r['status']=='complete':groups.setdefault(r['source'],[]).append(r)
  metrics={}
  for k in exp.METRICS:
   means=[];gains=[]
   for src,rows in groups.items():
    means.append(np.mean([r['metrics'][k] for r in rows]))
    gains.append(np.mean([exp.read(exp.OUT/'evaluation'/name/(r['id']+'.json'))['metrics'][k]-r['metrics'][k] for r in rows]))
   arr=np.array(gains);boot=arr[rng.integers(len(arr),size=(10000,len(arr)))].mean(1)
   metrics[k]=dict(mean=float(np.mean(means)),gain_vs_uncapped=float(arr.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
  deg=np.array([r['metrics']['pve_h_mm']-exp.read(exp.OUT/'evaluation/g0'/(r['id']+'.json'))['metrics']['pve_h_mm'] for r in rs if r['status']=='complete'])
  results[name]=dict(metrics=metrics,conditions=len(rs),sources=len(groups),over5_count=int((deg>5).sum()),worst_degradation=float(deg.max()),
   cap_steps=sum(sum(t.get('cap_applied',False) for t in r.get('trace',[])) for r in rs))
 rt.write(OUT/'summary.json',dict(plan_sha=rt.sha(OUT/'plan.json'),results=results,small_observed_panel=True,inference_only=True))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','infer','evaluate','summarize']);p.add_argument('--name',choices=METHODS);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 if a.action in ['plan','summarize']:globals()[a.action]()
 else:globals()[a.action](a.name,a.rank,a.workers)
