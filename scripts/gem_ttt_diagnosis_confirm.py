"""Strict separate-process deployment inference and offline confirmation scoring."""
import sys,json,time,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import torch,numpy as np
from gem_ttt_diagnosis import Adapter,OUT,name,save_prediction,score
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure

def infer(rank,workers):
 rt.precision();rt.verify_seal();a=Adapter(rt.config());selection=json.loads((OUT/'selection.json').read_text());plan=json.loads((OUT/'plan.json').read_text())
 with forbid_labels():
  for row in rt.rows('development')[rank::workers]:
   ident=row['job']['id'];dest=OUT/'deployment_receipts'/f'{ident}.json'
   if dest.exists():continue
   begin=time.monotonic();ep,inp=rt.load_episode(row);record=dict(id=ident,source=row['job']['source_group'],source_sha=plan['source_sha'],inference_sha=rt.sha(Path(__file__)),selection_sha=rt.sha(OUT/'selection.json'),input_sha=rt.sha(rt.OUT/'inputs'/ident/'receipt.json'),labels_read=False,records=[])
   if ep is None:rt.write(dest,dict(**record,status='input_failure'));continue
   a.shape_cache={};a.freeze_shape=False
   with torch.no_grad():base=a.reconstruct(ep['final'],None)
   if not all(torch.isfinite(v).all() for v in base['parameters'].values()):rt.write(dest,dict(**record,status='numerical_failure'));continue
   record['baseline_prediction']=save_prediction(OUT/'predictions/b0'/ident,base,ep,{},inp)
   for cfg in selection['configs']:
    a.freeze_shape=cfg['freeze_shape'];failure=None;trace=[]
    try:
     w,trace=adapt_episode(a,ep,dict(inner_steps=cfg['steps'],inner_lr=cfg['lr'],inner_clip=None,loss_mode=cfg['mode']))
     with torch.no_grad():pred=a.reconstruct(ep['final'],w)
     if not all(torch.isfinite(v).all() for v in pred['parameters'].values()):raise AdaptationFailure('Nonfinite prediction')
    except AdaptationFailure as exc:failure=str(exc);pred=base
    assert torch.equal(pred['root_world'],base['root_world'])
    result=dict(name=name(cfg),config=cfg,trace=trace,fallback=failure,drift={k:float((pred['parameters'][k]-base['parameters'][k]).square().mean().sqrt()) for k in ['betas','body_pose','global_orient']})
    result['fast_weight_sha256']=None if failure else hashlib.sha256(w.detach().cpu().numpy().tobytes()).hexdigest()
    result['prediction']=save_prediction(OUT/'predictions'/name(cfg)/ident,pred,ep,cfg,inp);record['records'].append(result)
   rt.write(dest,dict(**record,status='complete',seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/1024**3));print('inferred',ident,flush=True)
 a.close()

def evaluate(rank,workers):
 from motionttt.experiments.gem.offline import Geometry,Labels
 from motionttt.experiments.gem.evaluation import body_model
 rt.precision();geometry=Geometry();labels=Labels(geometry);body=body_model()
 for row in rt.rows('development')[rank::workers]:
  ident=row['job']['id'];dest=OUT/'development/records'/f'{ident}.json'
  if dest.exists():continue
  record=json.loads((OUT/'deployment_receipts'/f'{ident}.json').read_text());assert record['labels_read'] is False
  if record['status']!='complete':rt.write(dest,record);continue
  ep,_=rt.load_episode(row);label=labels.load(row,ep,full=True)
  def decode(method,binding):
   path=OUT/'predictions'/method/ident/'body.npz';assert rt.sha(path)==binding['prediction_sha256']
   with np.load(path) as z:
    assert np.array_equal(z['frame_ids'],ep['frame_ids'].numpy())
    params={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
   with torch.no_grad():
    v=body(**params).vertices;T=ep['final']['T_camera_from_world'].cuda();world=torch.einsum('tnc,tcd->tnd',v-T[:,None,:3,3],T[:,:3,:3])
   return dict(vertices_world=world)
  with torch.no_grad():
   base=decode('b0',record['baseline_prediction']);record['baseline']=score(base,label,geometry,ep,row)
   for item in record['records']:
    pred=decode(item['name'],item['prediction']);item['metrics']=score(pred,label,geometry,ep,row)
    item['output_rms_mm']=float((pred['vertices_world']-base['vertices_world']).square().mean().sqrt()*1000)
  record['labels_loaded_for_offline_evaluation']=True;record['full_label_sha']=label['full_label_sha256'];rt.write(dest,record)
  print('evaluated',ident,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['infer','evaluate']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args();globals()[x.action](x.rank,x.workers)
