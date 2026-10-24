"""Independent artifact/accounting postflight; never fabricates image review."""
import argparse,json,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import gem_meta_budget as exp
rt=exp.rt;OUT=exp.OUT

def numerical():
 p=exp.bound();summary=exp.read(OUT/'summary.json');checks=[];training={}
 for name,job in exp.JOBS.items():
  folder=OUT/'training'/name;done=exp.read(folder/'complete.json');cp=folder/'final.pt'
  assert done['complete'] and done['updates']==job['target'] and done['final_sha']==rt.sha(cp)
  state=torch.load(cp,map_location='cpu',weights_only=False)
  assert state['updates']==job['target'] and state['basis'].shape==(1024,96)
  assert torch.isfinite(state['basis']).all() and len(state['rng'])==2
  assert state['optimizer']['state'] and len(state['optimizer']['param_groups'])==1
  events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines()]
  success=[e for e in events if 'failure' not in e]
  assert len(success)==64 and len({e['id'] for e in success})==64
  expected_start=65 if job['parent'] else 1
  assert [e['updates'] for e in success]==list(range(expected_start,expected_start+64))
  schedule=p['schedules'][str(job['seed'])]
  assert [e['id'] for e in events]==schedule[64 if job['parent'] else 0:state['cursor']]
  singular=torch.linalg.svdvals(state['basis'])
  h=torch.randn(4,1024,generator=torch.Generator().manual_seed(20261024));w=torch.zeros(1024,96)
  assert torch.equal(h,h+(torch.nn.functional.layer_norm(h,(1024,))@state['basis'])@w.T)
  training[name]=dict(updates=done['updates'],new_effective_updates=len(success),attempts=len(events),
   failures=[e for e in events if 'failure' in e],unique_conditions=done['unique_conditions'],
   new_unique_clips=len({next(r['job']['row']['candidate_id'] for r in rt.rows('train') if r['job']['id']==e['id']) for e in success}),checkpoint_sha=rt.sha(cp),
   elapsed_seconds=done['elapsed_seconds'],median_update_seconds=float(np.median([e['seconds'] for e in success])),
   singular_max=float(singular.max()),singular_min=float(singular.min()),basis_norm=float(state['basis'].norm()),
   first16_objective_mean_m=float(np.mean([e['outer_loss_m'] for e in success[:16]])),
   last16_objective_mean_m=float(np.mean([e['outer_loss_m'] for e in success[-16:]])),
   first16_gradient_mean=float(np.mean([e['gradient_norm'] for e in success[:16]])),
   last16_gradient_mean=float(np.mean([e['gradient_norm'] for e in success[-16:]])),
   training_curve_warning='Changing episodes: these window means do not establish convergence')
 for name in exp.METHODS:
  for ident in p['development_ids']:
   rec=exp.read(OUT/'evaluation'/name/(ident+'.json'))
   if rec['status'] not in ['complete','ready','fallback']:
    checks.append(dict(name=name,id=ident,status=rec['status'],na_retained=True));continue
   path=OUT/'predictions'/name/ident/'body.npz';assert path.exists()
   if name!='g0':assert rec.get('labels_read') is False
   if 'prediction' in rec:assert rec['prediction']['prediction_sha256']==rt.sha(path)
   with np.load(path) as z,np.load(rt.OUT/'predictions/g0'/ident/'body.npz') as b:
    assert np.array_equal(z['root_world'],b['root_world'])
    assert np.array_equal(z['frame_ids'],b['frame_ids'])
    for k in ['betas','body_pose','global_orient','transl','projected_uv']:
     assert np.isfinite(z[k]).all(),(name,ident,k)
   if name in exp.JOBS or name=='HV_s11_n64':
    infer=OUT/'inference'/name/(ident+'.json')
    if infer.exists():
     inf=exp.read(infer);assert inf['labels_read'] is False
     assert inf['prediction']['input_sha']==exp.read(rt.OUT/'inputs'/ident/'receipt.json')['episode_sha256']
   checks.append(dict(name=name,id=ident,status=rec['status'],prediction_sha=rt.sha(path),root_exact=True))
 for a,b in [('H_s11_n128','HV_s11_n128'),('H_s29_n64','HV_s29_n64')]:
  ea=[json.loads(l)['id'] for l in (OUT/'training'/a/'events.jsonl').read_text().splitlines()]
  eb=[json.loads(l)['id'] for l in (OUT/'training'/b/'events.jsonl').read_text().splitlines()]
  assert ea==eb,'Outer-loss comparison used different training schedule'
 exits={q.name:exp.read(q)['exit_code'] for q in (OUT/'processes').glob('*.exit.json')}
 assert exits and all(v==0 for v in exits.values())
 receipt=dict(complete=True,plan_sha=rt.sha(OUT/'plan.json'),summary_sha=rt.sha(OUT/'summary.json'),
  postflight_source_sha=rt.sha(__file__),training=training,prediction_checks=checks,
  status_records=len(checks),all_prediction_sha_finite_frame_root_checks=True,process_exits=exits,
  new_steps_total=sum(x['new_effective_updates'] for x in training.values()),
  claim_scope='Observed BEDLAM development only; full visual approval is separate')
 rt.write(OUT/'numerical_postflight.json',receipt)
 print(json.dumps({k:receipt[k] for k in ['complete','status_records','new_steps_total']}),flush=True)

def decode_media():
 import cv2
 rows=[];media={}
 roots=[('main',OUT/'visual',OUT/'visual/selection.json'),('early',OUT/'early_visual/visual',OUT/'early_visual/selection.json')]
 for panel,base,selection in roots:
  p=exp.read(selection)
  for ident in p['ids']:
   folder=base/ident;m=exp.read(folder/'manifest.json')
   if m.get('unavailable'):rows.append(dict(panel_set=panel,id=ident,unavailable=True));continue
   assert m['methods']==['GT',*p['methods']]
   for filename,sha in m['media'].items():
    q=Path(filename);assert rt.sha(q)==sha;media[filename]=sha
   path=folder/'paired.mp4';cap=cv2.VideoCapture(str(path));frames=0
   while True:
    ok,frame=cap.read()
    if not ok:break
    assert frame is not None and frame.size;frames+=1
   cap.release();assert frames==m['frames']
   rows.append(dict(panel_set=panel,id=ident,decoded_frames=frames,media_sha=rt.sha(path),
    boundary_images=len([f for f in m['media'] if '/boundary_' in f]),ordered_images=len([f for f in m['media'] if '/ordered_' in f])))
 rt.write(OUT/'visual/decode_check.json',dict(complete=True,selection_sha=rt.sha(OUT/'visual/selection.json'),
  early_selection_sha=rt.sha(OUT/'early_visual/selection.json'),manifests=rows,media=media,
  continuous_playback=False,decode_is_not_visual_approval=True,source_sha=rt.sha(__file__)))
 print('Decoded media',len(rows),len(media),sum(r.get('decoded_frames',0) for r in rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['numerical','decode']);a=p.parse_args()
 numerical() if a.action=='numerical' else decode_media()
