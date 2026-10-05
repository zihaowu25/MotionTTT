"""Sealed new-source follow-up. No labels enter cache construction or adaptation."""
from pathlib import Path
import sys,argparse,json,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
import train_sampling_alignment as t
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
OUT=ROOT/'assets/diagnostics/diffusion_holdout_v1'
def seal():
 cfg=t.config();audit=json.loads((OUT/'visual_audit/review.json').read_text());assert audit['approved'] and audit['actual_image_inspection']
 modes=['init_static','projection_static','projection_meta'];weights={}
 for s in cfg['seeds']:
  for m in modes:
   p=t.OUT/f'seed_{s}_{m}/checkpoint.pt';weights[f'{s}_{m}']={'path':str(p),'sha256':d.sha256_file(p)}
 p={'sealed_before_metrics':True,'selection':'projection_meta fixed before new-source metrics; init_static and projection_static controls; fixed zero/raw-SGD and zero/normalized-SGD controls','primary':'FP32 projection_meta vs same-seed static and vs frozen; TF32 sensitivity secondary','modes':modes,'seeds':cfg['seeds'],'weights':weights,'config':cfg,'config_sha256':d.sha256_file(t.OUT/'config.json'),'index_sha256':d.sha256_file(OUT/'episode_index.json'),'audit_sha256':d.sha256_file(OUT/'visual_audit/review.json'),'normalization_strength':.01,'steps':3,'precisions':['fp32','tf32'],'root_protocol':'same original frozen trajectory for every variant; only centered pose validated','source_files':{str(Path(__file__).relative_to(ROOT)):d.sha256_file(__file__)},'new_sources_absent_from_earlier_bottleneck_diagnostics':5,'official_test':False,'new_sources_are_validation':True,'no_hyperparameter_tuning_after_release':True}
 assert not (OUT/'selection.json').exists();d.write(OUT/'selection.json',p);print('Sealed',len(weights),flush=True)
def binding():
 p=json.loads((OUT/'selection.json').read_text());assert d.sha256_file(OUT/'episode_index.json')==p['index_sha256'];assert d.sha256_file(OUT/'visual_audit/review.json')==p['audit_sha256'];assert d.sha256_file(t.OUT/'config.json')==p['config_sha256']
 for f,h in p['source_files'].items():assert d.sha256_file(ROOT/f)==h
 for x in p['weights'].values():assert d.sha256_file(x['path'])==x['sha256']
 return p

def worker(rank,workers):
 plan=binding();rows=json.loads((OUT/'episode_index.json').read_text());prov=d.provider();a=DiffusionAdapter(prov);cfg=plan['config'];cks={k:torch.load(x['path'],map_location='cuda',weights_only=True) for k,x in plan['weights'].items()};initial_basis=a.basis.clone()
 for r in rows[rank::workers]:
  ep=d.load(r);torch.backends.cuda.matmul.allow_tf32=True;c={}
  for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]:
   c[name]=a.prepare(task,seed)
   if name=='final':assert float((c[name]['baseline_mesh']-task.proposal.mesh_world()).abs().max())<1e-5
  dest=OUT/'evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True);predictions={};record={'job':r['job'],'variants':{},'labels_used_for_adaptation':False,'selection_sha256':d.sha256_file(OUT/'selection.json')}
  for precision in plan['precisions']:
   torch.backends.cuda.matmul.allow_tf32=precision=='tf32';torch.backends.cudnn.allow_tf32=precision=='tf32';a.basis=initial_basis
   base=a.generate(c['final'],a.initial_weight())[0];predictions[precision+'_frozen']=base
   torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
   for control in ['zero_raw','zero_normalized']:
    W=a.initial_weight();norm0=None
    for _ in range(3):
     loss=t.chunk_recovery(a,c,ep,W,'2d',None);g=torch.autograd.grad(loss,W)[0]
     if norm0 is None:norm0=g.norm().detach()
     lr=cfg['inner_lr'] if control=='zero_raw' else plan['normalization_strength']/3/norm0
     W=(W-lr*g).detach().requires_grad_(True)
    torch.backends.cuda.matmul.allow_tf32=precision=='tf32';torch.backends.cudnn.allow_tf32=precision=='tf32';predictions[precision+'_'+control]=a.generate(c['final'],W)[0];torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
   for k,ck in cks.items():
    a.basis=ck['basis']
    for adapt in [False,True]:
     W=ck['weight'].clone().detach().requires_grad_(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
     if adapt:W=t.adapt(a,c,ep,W,cfg,False)
     torch.backends.cuda.matmul.allow_tf32=precision=='tf32';torch.backends.cudnn.allow_tf32=precision=='tf32';predictions[precision+'_'+k+('_ttt' if adapt else '_static')]=a.generate(c['final'],W)[0]
   a.basis=initial_basis
  # Only after all label-free predictions: load independent offline evaluation GT.
  gt,valid,erased=d.labels(r,ep);roots=torch.einsum('n,tnc->tc',c['final']['root_weights'],c['final']['baseline_mesh']);record['erased_count']=int(erased.sum());assert record['erased_count']>0
  for k,pred in predictions.items():
   assert bool(torch.isfinite(pred.mesh_world).all());assert torch.equal(pred.root_world,roots)
   precision=k.split('_')[0];record['variants'][k]=d.metric(pred,gt,valid,erased,predictions[precision+'_frozen'].centered_mesh)
   np.savez_compressed(dest/(k+'.npz'),centered_mesh=pred.centered_mesh.cpu().numpy(),root_world=pred.root_world.cpu().numpy())
  np.savez_compressed(dest/'reference.npz',gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy());d.write(dest/'results.json',record);print(r['job']['id'],flush=True)
 a.close()
def summary():
 p=binding();rows=[json.loads(f.read_text()) for f in sorted((OUT/'evaluation').glob('*/results.json'))];assert len(rows)==10;result={}
 for precision in p['precisions']:
  result[precision]={};baseline=np.mean([r['variants'][precision+'_frozen']['erased_pve_mm'] for r in rows]);result[precision]['frozen_pve_mm']=float(baseline)
  configs=[('zero_raw',None),('zero_normalized',None)]+[(m+'_'+suffix,m) for m in p['modes'] for suffix in ['static','ttt']]
  for name,mode in configs:
   keys=[precision+'_'+name] if mode is None else [f'{precision}_{s}_{name}' for s in p['seeds']];groups={};same={};values=[]
   for r in rows:
    error=np.mean([r['variants'][k]['erased_pve_mm'] for k in keys]);values.append(error);group=r['job']['source_group'];groups.setdefault(group,[]).append(r['variants'][precision+'_frozen']['erased_pve_mm']-error)
    if name.endswith('_ttt'):same.setdefault(group,[]).append(np.mean([r['variants'][f'{precision}_{s}_{mode}_static']['erased_pve_mm'] for s in p['seeds']])-error)
   def stats(g):
    a=np.array([np.mean(x) for x in g.values()]);rng=np.random.default_rng(20261005);ci=np.quantile(rng.choice(a,(10000,len(a))).mean(1),[.025,.975]);return {'gain_mm':float(a.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((a>0).sum()),'source_gains':dict(zip(g.keys(),a.tolist()))}
   result[precision][name]={'pve_mm':float(np.mean(values)),'vs_frozen':stats(groups)}
   if same:result[precision][name]['vs_same_static']=stats(same)
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['seal','worker','summary']);ap.add_argument('--rank',type=int,default=0);ap.add_argument('--workers',type=int,default=5);args=ap.parse_args();{'seal':seal,'worker':lambda:worker(args.rank,args.workers),'summary':summary}[args.mode]()
