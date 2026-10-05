"""Offline new-source direction diagnosis after sealed evaluation; uses GT explicitly."""
from pathlib import Path
import argparse,json,sys,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
import train_sampling_alignment as t
from evaluate_diffusion_holdout import binding,OUT
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
DEST=OUT/'sampling_direction_diagnosis'
def worker(rank,workers):
 p=binding();rows=json.loads((OUT/'episode_index.json').read_text());prov=d.provider();a=DiffusionAdapter(prov);ck=torch.load(p['weights']['11_projection_meta']['path'],map_location='cuda',weights_only=True);base_basis=a.basis.clone();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 for r in rows[rank::workers]:
  ep=d.load(r);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;c={name:a.prepare(task,seed) for name,task,seed in [('final',ep.final_task,r['job']['seed']+3000)]+[(f'support_{i}',s.task,r['job']['seed']+1000+i) for i,s in enumerate(ep.support)]};torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;gt,valid,erased=d.labels(r,ep);record={'job':r['job'],'uses_3D_GT':True,'not_deployable_or_benchmark_results':True,'hidden_gradient':'full50 guided sampling autograd, including original internal stop-gradient semantics','source_sha256':d.sha256_file(__file__),'variants':{}}
  for name,basis,initial in [('zero',base_basis,a.initial_weight()),('meta',ck['basis'],ck['weight'])]:
   a.basis=basis;W=initial.detach().clone().requires_grad_(True);g2=torch.autograd.grad(t.chunk_recovery(a,c,ep,W,'2d',None),W)[0];gs=torch.autograd.grad(t.chunk_recovery(a,c,ep,W,'GT_S3D',gt),W)[0];sample=differentiable_sample(a,c['final'],W);v=a.decode(sample,c['final']['batch'],c['final']['root_weights'],True);hidden=(torch.sqrt((v.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[erased].mean();gh=torch.autograd.grad(hidden,W)[0]
   def cosine(g):return float((g*gh).sum()/(g.norm()*gh.norm()).clamp_min(1e-20))
   row=r['job']['row'];obs=d.load_observation_bundle(row['observations']);lab=d.load_motion_labels(row['labels'],obs.frame_ids).to('cuda');uv,_,legal=d.project_world(lab.mesh_world,ep.targets);S=torch.stack([s.target_mask for s in ep.support]).any(0)&legal&valid;pix=torch.linalg.vector_norm(uv-ep.targets.uv,dim=-1)[S]
   base=a.generate(c['final'],W)[0];fast=W
   for _ in range(3):
    loss=t.chunk_recovery(a,c,ep,fast,'GT_S3D',gt);g=torch.autograd.grad(loss,fast)[0];fast=(fast-.01/3*g/gs.norm()).detach().requires_grad_(True)
   oracle=a.generate(c['final'],fast)[0];record['variants'][name]={'self2d_cos_hidden3d':cosine(g2),'accurate_support3d_cos_hidden3d':cosine(gs),'gradient2d_norm':float(g2.norm()),'gradient3d_norm':float(gs.norm()),'observed2d_gt_consistency_pixel_median':float(pix.median()),'base':d.metric(base,gt,valid,erased,base.centered_mesh),'accurate_support3d_DIAGNOSTIC':d.metric(oracle,gt,valid,erased,base.centered_mesh)}
  a.basis=base_basis;d.write(DEST/(r['job']['id']+'.json'),record);print(r['job']['id'],flush=True)
 a.close()
def summary():
 rows=[json.loads(f.read_text()) for f in DEST.glob('*.json') if f.name not in ('summary.json','exit_codes.json')];assert len(rows)==10;out={}
 for name in ['zero','meta']:
  v=[r['variants'][name] for r in rows];out[name]={'conditions':10,'median_self2d_cos':float(np.median([x['self2d_cos_hidden3d'] for x in v])),'negative_self2d_conditions':sum(x['self2d_cos_hidden3d']<0 for x in v),'median_accurateS_cos':float(np.median([x['accurate_support3d_cos_hidden3d'] for x in v])),'negative_accurateS_conditions':sum(x['accurate_support3d_cos_hidden3d']<0 for x in v),'median_2dGT_consistency_pixels':float(np.median([x['observed2d_gt_consistency_pixel_median'] for x in v])),'oracle_gain_mm':float(np.mean([x['base']['erased_pve_mm']-x['accurate_support3d_DIAGNOSTIC']['erased_pve_mm'] for x in v])),'oracle_mean_rms_mm':float(np.mean([x['accurate_support3d_DIAGNOSTIC']['rms_change_mm'] for x in v]))}
 d.write(DEST/'summary.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['worker','summary']);ap.add_argument('--rank',type=int,default=0);ap.add_argument('--workers',type=int,default=5);args=ap.parse_args();worker(args.rank,args.workers) if args.mode=='worker' else summary()
