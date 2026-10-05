"""Paired support-input ablation with frozen deployment inputs and one 2D loss."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,torch,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_recovery
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
from train_diffusion_pilot import chunk_recovery
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask
OUT=ROOT/'assets/diagnostics/support_context_v3'
def rows():return json.loads((OUT/'episode_index.json').read_text())
def gate():
 p=json.loads((OUT/'plan.json').read_text());assert all(d.sha256_file(ROOT/f)==h for f,h in p['source_files'].items());v=json.loads((OUT/'visual_audit/review.json').read_text());assert v['approved'] and v['actual_image_inspection'];assert v['plan_sha256']==d.sha256_file(OUT/'plan.json') and v['index_sha256']==d.sha256_file(OUT/'episode_index.json');assert set(v['condition_ids'])=={r['job']['id'] for r in rows()}
 for s in v['sheets']:assert d.sha256_file(s['path'])==s['sha256']
def load_cache(r):
 path=OUT/'cache'/(r['job']['id']+'.pt');h=json.loads(path.with_suffix('.json').read_text());assert d.sha256_file(path)==h['sha256'];torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);state=torch.load(path,map_location='cuda',weights_only=True);assert state['bank_sha256']==r['sha256'] and not state['contains_labels'];return state['caches']
def identical(a,b):
 if isinstance(a,torch.Tensor):assert torch.equal(a,b),'deployment tensor changed'
 elif isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:identical(a[k],b[k])
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for x,y in zip(a,b):identical(x,y)
 else:assert a==b

def export():
 dest=OUT/'visual_audit';dest.mkdir(parents=True,exist_ok=True);cards=[];sheets=[]
 for no,r in enumerate(rows()):
  old=r['parent']
  from motionttt.data.episode_bank import load_episode_bank
  ep,_=load_episode_bank(r['path'],'cpu',r['metadata']);obs=load_observation_bundle(r['job']['row']['observations']);lab=load_motion_labels(r['job']['row']['labels'],obs.frame_ids);uv,_,legal=project_world(lab.mesh_world,ep.targets);D=load_mask(old['metadata']['deployment_mask_path']);C=load_mask(old['metadata']['check_mask_path']);S=[load_mask(s['mask_path']) for s in old['metadata']['support']];times=[]
  for label,mask in [('C removed',C),('S0',S[0]),('S1',S[1]),('D',D)]:
   inds=np.where(mask.reshape(len(mask),-1).any(1))[0];assert len(inds);times.append((label,int(inds[len(inds)//2]),mask))
  panels=[]
  for title,t,mask in times:
   rgb=cv2.cvtColor(cv2.imread(obs.rgb_paths[t]),cv2.COLOR_BGR2RGB);variants=[rgb.copy(),rgb.copy(),rgb.copy(),rgb.copy()];idx=1 if title=='S1' else 0;variants[2][(D|C|S[idx])[t]]=0;variants[3][(D|S[idx])[t]]=0
   for v,point in enumerate(uv[t].numpy()):
    if bool(legal[t,v]&lab.label_valid[t,v]) and 0<=point[0]<rgb.shape[1] and 0<=point[1]<rgb.shape[0]:cv2.circle(variants[1],tuple(point.astype(int)),2,(20,230,30),-1)
   rr=[]
   for name,img in zip(['RGB','GT audit','old D+C+S','new D+S'],variants):
    h,w=img.shape[:2];canvas=np.full((205,270,3),245,np.uint8);scale=min(264/w,170/h);small=cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))));yy=30+(170-small.shape[0])//2;xx=(270-small.shape[1])//2;canvas[yy:yy+small.shape[0],xx:xx+small.shape[1]]=small;cv2.putText(canvas,f'{title} f{t}: {name}',(3,18),cv2.FONT_HERSHEY_SIMPLEX,.37,(15,15,15),1);rr.append(canvas)
   panels.append(np.concatenate(rr,axis=1))
  card=np.concatenate(panels);head=np.full((36,card.shape[1],3),250,np.uint8);cv2.putText(head,f'{no+1:02d} {r["job"]["split"]} {r["job"]["source_group"]} {r["job"]["part"]}',(4,15),cv2.FONT_HERSHEY_SIMPLEX,.42,(10,10,10),1);cv2.putText(head,r['job']['id'][-100:],(4,31),cv2.FONT_HERSHEY_SIMPLEX,.35,(10,10,10),1);cards.append((np.concatenate([head,card]),r['job']['id']))
  if len(cards)==4:
   img=np.concatenate([np.concatenate([cards[0][0],cards[1][0]],1),np.concatenate([cards[2][0],cards[3][0]],1)],0);f=dest/f'support_context_{len(sheets)+1:02d}.jpg';cv2.imwrite(str(f),cv2.cvtColor(img,cv2.COLOR_RGB2BGR));sheets.append({'path':str(f),'sha256':d.sha256_file(f),'condition_ids':[x[1] for x in cards]});cards=[]
 d.write(dest/'export.json',{'approved':False,'actual_image_inspection':False,'plan_sha256':d.sha256_file(OUT/'plan.json'),'index_sha256':d.sha256_file(OUT/'episode_index.json'),'sheets':sheets,'condition_ids':[r['job']['id'] for r in rows()],'renderer_sha256':d.sha256_file(__file__),'scope':'C midpoint, both S midpoints and D midpoint; full prepared RGB coordinate frame; GT only for offline visual audit'});print('exported',len(sheets),flush=True)

def online(a,cache,ep,cfg):
 """Label-free online boundary: no labels, masks from GT, or label paths."""
 W=a.initial_weight();trace=[]
 for step in range(3):
  loss=chunk_recovery(a,cache,ep,W,'2d',None);g=torch.autograd.grad(loss,W)[0];assert torch.isfinite(g).all();trace.append({'step':step,'loss':float(loss),'gradient_norm':float(g.norm())});W=(W-cfg['inner_lr']*g).detach().requires_grad_(True)
 loss=float(chunk_recovery(a,cache,ep,W,'2d',None));pred,_=a.generate(cache['final'],W);assert torch.isfinite(pred.mesh_world).all();return pred,{'trace':trace,'support_loss_after':loss,'fast_weight_norm':float(W.norm())}

def evaluate(rank,workers):
 gate();cfg=c.config();a=DiffusionAdapter(d.provider());torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;weights={'untrained':c.initial_basis(a)}
 for seed in [11,29,47]:
  f=c.OUT/'training'/f'motion40_seed_{seed}'/'step_0256.pt';assert d.sha256_file(f)==json.loads(f.with_suffix('.json').read_text())['sha256'];weights[f'motion40_{seed}_256']=torch.load(f,map_location='cuda',weights_only=True)['basis']
 for r in rows()[rank::workers]:
  old=r['parent'];ep=d.load(r);oe=d.load(old);nc=load_cache(r);oc=c.load_cache(old);identical(nc['final'],oc['final']);assert torch.equal(ep.O,oe.O) and torch.equal(ep.H,oe.H);assert all(torch.equal(x.target_mask,y.target_mask) for x,y in zip(ep.support,oe.support));dest=OUT/'evaluation'/r['job']['id'];dest.mkdir(parents=True,exist_ok=True);file=dest/'results.json';rec=json.loads(file.read_text()) if file.exists() else {'job':r['job'],'bank_sha256':r['sha256'],'parent_bank_sha256':old['sha256'],'variants':{},'deployment_cache_tensor_identical':True,'targets_M_identical':True,'labels_used_for_updates':False};base=a.generate(nc['final'],a.initial_weight())[0]
  # All online predictions are produced before labels are loaded.
  pending=[]
  for name,basis in weights.items():
   for protocol,cache,episode in [('DCS',oc,oe),('DS',nc,ep)]:
    key=name+'_'+protocol
    if key in rec['variants']:continue
    a.basis=basis;pred,meta=online(a,cache,episode,cfg);assert float((pred.root_world-base.root_world).abs().max())==0;pending.append((key,d.tree(pred.centered_mesh,'cpu'),d.tree(pred.root_world,'cpu'),meta))
  gt,valid,erased=d.labels(old,oe);visible=oe.O&valid
  def metrics(mesh):
   e=torch.linalg.vector_norm(mesh-gt,dim=-1)*1000;return {'erased_pve_mm':float(e[erased].mean()),'visible_pve_mm':float(e[visible].mean()),'all_pve_mm':float(e[valid].mean()),'rms_change_mm':float((mesh-base.centered_mesh).square().sum(-1).mean().sqrt()*1000)}
  rec['baseline']=metrics(base.centered_mesh);np.savez_compressed(dest/'reference.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),erased_mask=erased.cpu().numpy(),visible_mask=visible.cpu().numpy())
  for key,mesh,root,meta in pending:
   rec['variants'][key]={**meta,'metrics':metrics(mesh.to('cuda')),'root_max_abs_m':0.};np.savez_compressed(dest/(key+'.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy());d.write(file,rec)
  print('evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 recs=[json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text()) for r in rows()];result={}
 for split in ['train','validation']:
  subset=[r for r in recs if r['job']['split']==split];ss={}
  for name,seeds in [('untrained',['untrained']),('motion40_256',[f'motion40_{s}_256' for s in [11,29,47]])]:
   sg={}
   for r in subset:
    for protocol in ['DCS','DS']:
     m=[r['variants'][s+'_'+protocol]['metrics'] for s in seeds];g=sg.setdefault(r['job']['source_group'],{});g.setdefault(protocol,[]).append({k:float(np.mean([v[k] for v in m])) for k in m[0]});g.setdefault('baseline',[]).append(r['baseline']) if protocol=='DCS' else None
   gains={};visible={}
   for comparison in ['DS_vs_DCS','DS_vs_frozen','DCS_vs_frozen']:
    first,second={'DS_vs_DCS':('DS','DCS'),'DS_vs_frozen':('DS','baseline'),'DCS_vs_frozen':('DCS','baseline')}[comparison];vals=np.array([np.mean([m['erased_pve_mm'] for m in x[second]])-np.mean([m['erased_pve_mm'] for m in x[first]]) for x in sg.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(vals,(10000,len(vals))).mean(1),[.025,.975]);gains[comparison]={'gain_mm_source_equal':float(vals.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((vals>0).sum()),'source_gains':dict(zip(sg,vals.tolist())),'visible_gain_mm_source_equal':float(np.mean([np.mean([m['visible_pve_mm'] for m in x[second]])-np.mean([m['visible_pve_mm'] for m in x[first]]) for x in sg.values()]))}
   ss[name]={'conditions':len(subset),'source_groups':len(sg),'comparisons':gains}
  result[split]=ss
 d.write(OUT/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args();{'export':export,'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
