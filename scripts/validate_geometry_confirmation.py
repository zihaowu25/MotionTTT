"""Fixed new-source confirmation of one label-free observation objective."""
from pathlib import Path
import sys,json,argparse,time,subprocess
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_observation_adaptation as prep
import diagnose_sampler_support as full
import diagnose_observation_geometry as geometry
import validate_diffusion_adaptation as d
from motionttt.observations.raster_occlusion import MASKER_VERSION
OUT=ROOT/'assets/diagnostics/geometry_confirmation_v11'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_confirmation_v2')
ASSET=ROOT/'assets/preparation/confirmation_v2'
DOC=ROOT/'skills/plan/046_20261005_geometry_confirmation_protocol.md'
VARIANTS={'full2d':(20261005,'full',.00817050402017486),'translation':(20261005,'translation',.006508099022575809),'similarity_20261005':(20261005,'similarity',.006968142606265848),'similarity_20261006':(20261006,'similarity',.006968142606265848),'similarity_20261007':(20261007,'similarity',.006968142606265848)}
def plan():
 OUT.mkdir(parents=True,exist_ok=True);assert not(OUT/'preparation_plan.json').exists();review=json.loads((ASSET/'visual_audit/review.json').read_text());assert review['actual_image_inspection'] and review['approved_for_fixed_confirmation'];assert review['manifest_sha256']==d.sha256_file(DATA/'manifests/clips.jsonl')
 rows=[json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()];assert len(rows)==10 and len({r['source_group'] for r in rows})==10;jobs=[]
 for r in sorted(rows,key=lambda r:d.hashlib.sha256(r['clip_id'].encode()).hexdigest()):
  side=int(d.hashlib.sha256(r['clip_id'].encode()).hexdigest()[:8],16)%2
  for part,pid in [('arm',2+side),('leg',4+side)]:
   jobs.append({'row':r,'split':'validation','source_group':r['source_group'],'clip_id':r['clip_id'],'part':part,'part_id':pid,'duration':1.,'seed':202610051100+len(jobs)*100,'id':r['candidate_id']+'_'+part+str(pid)+'_D1'})
 sources=[Path(__file__),ROOT/'scripts/prepare_observation_adaptation.py',ROOT/'scripts/diagnose_sampler_support.py',ROOT/'scripts/diagnose_observation_geometry.py',ROOT/'motionttt/backbones/diffusion_adapter.py',ROOT/'motionttt/backbones/differentiable_ddim.py']
 p={'jobs':jobs,'contains_labels':False,'formal_test_accessed':False,'checkpoint_sha256':d.sha256_file(prep.d.CKPT),'config_sha256':d.sha256_file(prep.d.CONFIG),'masker_version':MASKER_VERSION,'teacher_seeds':[4101],'photometric_factors':[],'unused_teacher_for_contract_only':True,'plan_document_sha256':d.sha256_file(DOC),'projection_review_sha256':d.sha256_file(ASSET/'visual_audit/review.json'),'manifest_sha256':d.sha256_file(DATA/'manifests/clips.jsonl'),'source_files':{str(q.relative_to(ROOT)):d.sha256_file(q) for q in sources},'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'variants':VARIANTS,'selection_reads_reconstruction_errors':False,'selection':'SHA; all ten retained independent RGB-source cases; arm and leg 1s'}
 d.write(OUT/'preparation_plan.json',p)
def binding(input_review=False):
 p=json.loads((OUT/'preparation_plan.json').read_text());assert p['variants']=={k:list(v) for k,v in VARIANTS.items()};assert p['manifest_sha256']==d.sha256_file(DATA/'manifests/clips.jsonl') and p['projection_review_sha256']==d.sha256_file(ASSET/'visual_audit/review.json') and p['plan_document_sha256']==d.sha256_file(DOC)
 assert all(d.sha256_file(ROOT/f)==h for f,h in p['source_files'].items())
 if input_review:
  r=json.loads((OUT/'visual_audit/review.json').read_text());assert r['actual_image_inspection'] and r['approved'] and r['plan_sha256']==d.sha256_file(OUT/'preparation_plan.json') and r['index_sha256']==d.sha256_file(OUT/'episode_index.json')
 return p
def prepare(rank,workers):
 binding();prep.OUT=OUT;prep.worker(rank,workers,None)
def index():
 binding();prep.OUT=OUT;prep.index();s=json.loads((OUT/'preparation_summary.json').read_text());assert s['complete']==20,'Retain all unavailable inputs before changing any protocol'
def rows():return json.loads((OUT/'episode_index.json').read_text())
def cache(rank,workers):
 binding(True);a=full.setup()
 for r in rows()[rank::workers]:
  file=OUT/'cache'/(r['job']['id']+'.pt');file.parent.mkdir(exist_ok=True);receipt=file.with_suffix('.json')
  if receipt.exists():assert d.sha256_file(file)==json.loads(receipt.read_text())['sha256'];continue
  ep=d.load(r);cc={};stats=[];print('preparing cache',r['job']['id'],flush=True);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
  for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]:
   cc[name]=a.prepare(task,seed);error=float((cc[name]['baseline_mesh']-task.proposal.mesh_world()).abs().max());assert error<1e-5,(name,error)
   roots=torch.einsum('n,tnc->tc',cc[name]['root_weights'],cc[name]['baseline_mesh']);stats.append({'task':name,'max_body_extent_m':float((cc[name]['baseline_mesh']-roots[:,None]).abs().max()),'max_world_m':float(cc[name]['baseline_mesh'].abs().max()),'baseline_max_abs_m':error})
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  assert all(s['max_body_extent_m']<5 and s['max_world_m']<1000 for s in stats),stats
  W=a.initial_weight();losses={mode:float(full.full_loss(a,cc,ep,W) if mode=='full' else geometry.geometry_loss(a,cc,ep,W,mode)) for mode in ['full','translation','similarity']};assert all(np.isfinite(v) for v in losses.values())
  for support in ep.support:
   anchors=support.task.context.allowed;assert not bool((anchors&support.target_mask).any());assert bool(support.target_mask.any())
  torch.save({'contains_labels':False,'bank_sha256':r['sha256'],'caches':d.tree(cc,'cpu'),'provider':a.provider.fingerprint()},file);d.write(receipt,{'sha256':d.sha256_file(file),'bank_sha256':r['sha256'],'contains_labels':False,'geometry':stats,'initial_support_losses':losses});print('cached',r['job']['id'],flush=True)
 a.close()
def load_cache(r):
 file=OUT/'cache'/(r['job']['id']+'.pt');assert d.sha256_file(file)==json.loads(file.with_suffix('.json').read_text())['sha256'];torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);state=torch.load(file,map_location='cuda',weights_only=True);assert state['contains_labels'] is False and state['bank_sha256']==r['sha256'];return state['caches']
def basis(seed):
 g=torch.Generator(device='cpu').manual_seed(seed);return torch.linalg.qr(torch.randn(512,96,generator=g),mode='reduced').Q.to('cuda').detach()
def evaluate(rank,workers):
 binding(True);a=full.setup()
 for r in rows()[rank::workers]:
  folder=OUT/'evaluation'/r['job']['id'];folder.mkdir(parents=True,exist_ok=True);record=folder/'results.json'
  if record.exists():assert set(json.loads(record.read_text())['variants'])==set(VARIANTS);continue
  ep=d.load(r);cc=load_cache(r);pending=[];base=a.generate(cc['final'],a.initial_weight())[0]
  for name,(seed,mode,lr) in VARIANTS.items():
   a.basis=basis(seed);pred,meta=full.online(a,cc,ep,lr) if mode=='full' else geometry.online(a,cc,ep,mode,lr);assert torch.equal(base.root_world,pred.root_world);pending.append((name,pred.centered_mesh.detach().cpu(),pred.root_world.detach().cpu(),meta))
  # All five deployable predictions precede any access to evaluation labels.
  gt,valid,erased=d.labels(r,ep);visible=ep.O&valid;assert bool(erased.any()) and bool(visible.any());metric=lambda mesh:{k:float((torch.linalg.vector_norm(mesh.to('cuda')-gt,dim=-1)*1000)[mask].mean()) for k,mask in [('erased_pve_mm',erased),('visible_pve_mm',visible),('all_pve_mm',valid)]}
  rec={'job':r['job'],'baseline':metric(base.centered_mesh),'variants':{},'labels_used_for_updates':False,'all_predictions_before_GT':True,'bank_sha256':r['sha256']};np.savez_compressed(folder/'reference.npz',centered_mesh=base.centered_mesh.cpu().numpy(),root_world=base.root_world.cpu().numpy(),gt_centered_mesh=gt.cpu().numpy(),valid_mask=valid.cpu().numpy(),erased_mask=erased.cpu().numpy(),visible_mask=visible.cpu().numpy())
  for name,mesh,root,meta in pending:
   meta['metrics']=metric(mesh);meta['basis_seed']=VARIANTS[name][0];meta['lr']=VARIANTS[name][2];rec['variants'][name]=meta;np.savez_compressed(folder/(name+'.npz'),centered_mesh=mesh.numpy(),root_world=root.numpy())
  d.write(record,rec);print('evaluated',r['job']['id'],flush=True)
 a.close()
def summary():
 binding(True);result={}
 for name in VARIANTS:
  for reference in ['frozen','full2d']:
   groups={};visible={}
   for r in rows():
    rec=json.loads((OUT/'evaluation'/r['job']['id']/'results.json').read_text());b=rec['baseline'] if reference=='frozen' else rec['variants']['full2d']['metrics'];v=rec['variants'][name]['metrics'];sg=r['job']['source_group'];groups.setdefault(sg,[]).append(b['erased_pve_mm']-v['erased_pve_mm']);visible.setdefault(sg,[]).append(b['visible_pve_mm']-v['visible_pve_mm'])
   x=np.array([np.mean(v) for v in groups.values()]);ci=np.quantile(np.random.default_rng(20261005).choice(x,(10000,len(x))).mean(1),[.025,.975]);result[name+'_vs_'+reference]={'gain_mm':float(x.mean()),'source_bootstrap95_mm':ci.tolist(),'positive_sources':int((x>0).sum()),'source_count':len(x),'visible_gain_mm':float(np.mean([np.mean(v) for v in visible.values()])),'source_gains':dict(zip(groups,x.tolist()))}
 primary=result['similarity_20261005_vs_frozen'];passed=primary['source_bootstrap95_mm'][0]>0 and primary['visible_gain_mm']>=0 and all(result[f'similarity_{seed}_vs_frozen']['gain_mm']>=0 for seed in [20261005,20261006,20261007]);d.write(OUT/'summary.json',{'results':result,'numeric_candidate_gate_passed':passed,'visual_gate_completed':False,'formal_test_accessed':False,'scope':'10 new people/actions, 20 fixed synthetic local conditions; known camera and frozen root; not an official benchmark'});print(json.dumps({'primary':primary,'numeric_candidate_gate_passed':passed}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','prepare','index','cache','evaluate','summary']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args();{'plan':plan,'prepare':lambda:prepare(x.rank,x.workers),'index':index,'cache':lambda:cache(x.rank,x.workers),'evaluate':lambda:evaluate(x.rank,x.workers),'summary':summary}[x.mode]()
