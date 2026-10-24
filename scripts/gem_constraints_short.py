"""v3: coverage-controlled Meta training with a visible-observation constraint.

Keeps all v1 sources immutable. Online objectives never load body labels.
"""
import argparse, collections, concurrent.futures, contextlib, json, os, sys, time, types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.distributed as dist
from motionttt.experiments.gem import runtime as rt
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.objectives import aligned_recovery
from motionttt.ttt.episodic import adapt_episode, AdaptationFailure
from motionttt.experiments.gem.inference import forbid_labels
OUT=ROOT/'assets/runs/gem_constraints_short_v4'
VARIANTS={'coverage_original':(0.,'hidden'),'coverage_visible':(1.,'hidden'),
          'coverage_balanced':(0.,'balanced'),'coverage_both':(1.,'balanced')}

def read(p):return json.loads(Path(p).read_text())
def binding():return {'script_sha':rt.sha(Path(__file__)),'old_seal_sha':rt.sha(rt.OUT/'protocol/seal.json'),'plan_sha':rt.sha(OUT/'plan.json')}

class Adapter(GEMAdapter):
    def __init__(self,cfg,visible_weight):super().__init__(cfg);self.visible_weight=visible_weight
    def support_loss(self,episode,weight,mode):
        if self.visible_weight==0:return super().support_loss(episode,weight,mode)
        losses=[];details=[]
        for support in episode['supports']:
            p=self.reconstruct(support['role'],weight,differentiable=True)
            anchors=support['anchors'].cuda();mask=support['target_mask'].cuda()
            if (p['depth'][anchors|mask]<=.01).any():raise AdaptationFailure('Nonpositive depth')
            args=(p['uv'],episode['target_uv'].cuda(),episode['target_confidence'].cuda())
            recovery,diag=aligned_recovery(*args,anchors,mask,episode['image_size'].cuda(),mode)
            if not anchors.any():raise AdaptationFailure('No visible constraint observations')
            visible,_=aligned_recovery(*args,torch.zeros_like(anchors),anchors,episode['image_size'].cuda(),'full2d')
            losses.append(recovery+self.visible_weight*visible)
            details.append(dict(**diag,recovery=float(recovery.detach()),visible=float(visible.detach())))
        return torch.stack(losses).mean(),details

def region_errors(pred,label,geometry):
    points=geometry.sparse(pred['vertices_world']);q=points-geometry.root(points)[:,None]
    e=torch.linalg.vector_norm(q-(label['sparse']-label['root'][:,None]),dim=-1)
    h=label['hidden']&label['valid'];v=label['valid']&~label['hidden']
    if not h.any() or not v.any():raise AdaptationFailure('Missing hidden/visible training region')
    return e[h].mean(),e[v].mean(),e[label['valid']].mean()

def meta_function(mode):
    from motionttt.experiments.gem.training import recomputed_meta_gradient
    def objective(pred,label,geometry):
        h,v,_=region_errors(pred,label,geometry)
        return h if mode=='hidden' else .5*(h+v)
    env=dict(recomputed_meta_gradient.__globals__);env['outer_loss']=objective
    return types.FunctionType(recomputed_meta_gradient.__code__,env,'constraint_meta_gradient')

def prepare():
    rt.verify_seal();rows=rt.rows('train')
    def inspect(row):
        p=rt.OUT/'inputs'/row['job']['id']/'receipt.json';assert rt.sha(p)==rt.sealed_inputs()[row['job']['id']]['receipt_sha256']
        return row,read(p)
    with concurrent.futures.ThreadPoolExecutor(16) as pool:records=list(pool.map(inspect,rows))
    good=[];excluded=[]
    for row,r in records:
        if r['status']=='ready' and len(r.get('support',[]))==2:good.append(row)
        else:excluded.append({'id':row['job']['id'],'status':r['status'],'reason':r.get('fallback_reason',r.get('reason'))})
    groups=collections.defaultdict(list)
    for r in good:groups[r['job']['row']['candidate_id']].append(r['job']['id'])
    # Stratify by render batch and limb, without making connected source groups sampling units.
    def select(rs,n):
        strata=collections.defaultdict(list)
        for r in sorted(rs,key=lambda r:rt.digest([11,r['job']['id']])):
            strata[(r['job']['row']['source_rendering_batch'],r['job']['part'])].append(r)
        keys=sorted(strata,key=lambda k:rt.digest(list(k)));seen=set();selected=[]
        while len(selected)<n and any(strata.values()):
            for k in keys:
                while strata[k]:
                    r=strata[k].pop(0);video=r['job']['row']['candidate_id']
                    if video not in seen:
                        seen.add(video);selected.append(r['job']['id']);break
                if len(selected)==n:break
        return selected
    schedule=select(good,64);boundaries=[32,64]
    development=select(rt.rows('development'),24)
    assert len(schedule)==64 and len(development)==24
    p={'version':'gem_constraints_short_v4','date':'2026-10-24','seed':11,'variants':VARIANTS,
       'train_candidates':len(rows),'trainable_conditions':len(good),'trainable_videos':len(groups),'excluded':excluded,
       'schedule':schedule,'cycle_boundaries':boundaries,'checkpoints':boundaries,
       'train_panel':schedule[:4],'development_panel':development[:8],'evaluation_ids':development,
       'old_seal_sha':rt.sha(rt.OUT/'protocol/seal.json'),'script_sha':rt.sha(Path(__file__)),
       'policy':'64 unique clips; fixed final64 unless shared time cutoff32; one seed; diagnostic not convergence; evaluation IDs sealed before results',
       'online':'similarity recovery + lambda * raw visible-anchor 2D residual; lambda=0 or1; same support inputs',
       'outer':'hidden-only or equal hidden/visible 595-point root-centered error',
       'not_modified':['backbone','RGB support caches','source split','root translation','inner lr0.03','inner K3','50 diffusion steps','rank96'],
       'old_training_comparator':'four variants same initialization, sequence,64 updates; historical models context only'}
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==p
    else:rt.write(OUT/'plan.json',p)
    print({k:p[k] for k in ['train_candidates','trainable_conditions','trainable_videos','cycle_boundaries','checkpoints']},flush=True)

def evaluate_panel(adapter,cfg,geometry,labels,plan,update,folder):
    allrows={r['job']['id']:r for r in rt.rows()};result=[]
    for split in ['train','development']:
        for ident in plan[split+'_panel']:
            row=allrows[ident];ep,_=rt.load_episode(row)
            if ep is None:result.append(dict(id=ident,split=split,status='input_failure'));continue
            try:
                with forbid_labels():
                    w,trace=adapt_episode(adapter,ep,cfg)
                    with torch.no_grad():base=adapter.reconstruct(ep['final'],None,full=True);pred=adapter.reconstruct(ep['final'],w,full=True)
                label=labels.load(row,ep,training=split=='train')
                with torch.no_grad():
                    before=[float(x)*1000 for x in region_errors(base,label,geometry)]
                    after=[float(x)*1000 for x in region_errors(pred,label,geometry)]
                result.append(dict(id=ident,split=split,status='complete',before_h_v_all=before,after_h_v_all=after,trace=trace))
            except AdaptationFailure as exc:result.append(dict(id=ident,split=split,status='fallback',reason=str(exc)))
    rt.write(folder/'panels'/f'update{update:05d}.json',dict(update=update,binding=binding(),records=result))

def train(variant,debug_steps=None):
    from datetime import timedelta
    distributed='LOCAL_RANK' in os.environ
    if distributed:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=timedelta(hours=2))
    primary=not distributed or dist.get_rank()==0
    rt.precision();rt.verify_seal();plan=read(OUT/'plan.json');assert plan['script_sha']==rt.sha(Path(__file__))
    from motionttt.experiments.gem.offline import Geometry,Labels
    lam,outer=VARIANTS[variant];adapter=Adapter(rt.config(),lam);adapter.basis=torch.nn.Parameter(adapter.basis.detach().clone())
    cfg=read(rt.OUT/'protocol/online.json');optimizer=torch.optim.Adam([adapter.basis],lr=3e-4)
    geometry=Geometry();labels=Labels(geometry);gradient_fn=meta_function(outer)
    folder=OUT/('debug' if debug_steps else 'training')/variant;folder.mkdir(parents=True,exist_ok=True)
    bind=dict(binding(),variant=variant,seed=11,world_size=dist.get_world_size() if distributed else 1)
    rows={r['job']['id']:r for r in rt.rows('train')};cursor=updates=0;seen=set()
    torch.manual_seed(11);latest=folder/'latest.pt'
    if latest.exists():
        receipt=read(latest.with_suffix('.complete.json'));assert rt.sha(latest)==receipt['sha256']
        state=torch.load(latest,map_location='cpu',weights_only=False);assert state['binding']==bind
        adapter.basis.data.copy_(state['basis'].cuda());optimizer.load_state_dict(state['optimizer'])
        cursor=state['cursor'];updates=state['updates'];seen=set(state['seen']);rng=state['rng'][dist.get_rank() if distributed else 0]
        torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'])
    def save(milestone=False,final=False):
        rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
        if distributed:
            rngs=[None]*dist.get_world_size();dist.all_gather_object(rngs,rng)
        else:rngs=[rng]
        if primary:
            state=dict(binding=bind,basis=adapter.basis.detach().cpu(),optimizer=optimizer.state_dict(),cursor=cursor,updates=updates,seen=sorted(seen),rng=rngs)
            paths=[latest]
            if milestone:paths.append(folder/f'update{cursor:05d}.pt')
            if final:paths.append(folder/'final.pt')
            for path in paths:
                tmp=path.with_suffix('.partial');torch.save(state,tmp);os.replace(tmp,path)
                rt.write(path.with_suffix('.complete.json'),dict(sha256=rt.sha(path),cursor=cursor,updates=updates,binding=bind,final=final))
    run=None
    if primary and not debug_steps:
        import wandb
        run=wandb.init(entity='zihao-wu',project='MotionTTT',name='GEM-short-v4-'+variant,id='gem-short-v4-'+variant+'-seed11',resume='allow',dir=str(folder),config=dict(variant=variant,visible_weight=lam,outer=outer,plan_sha=rt.sha(OUT/'plan.json')))
    target=min(debug_steps,len(plan['schedule'])) if debug_steps else len(plan['schedule'])
    if False and cursor==0 and not debug_steps:
        if primary:evaluate_panel(adapter,cfg,geometry,labels,plan,0,folder)
        if distributed:dist.barrier()
    while cursor<target:
        ident=plan['schedule'][cursor];row=rows[ident];ep,_=rt.load_episode(row);cursor+=1;begin=time.monotonic();optimizer.zero_grad(set_to_none=True)
        try:
            label=labels.load(row,ep,training=True)
            value,trace,gradient=gradient_fn(adapter,ep,cfg,label,geometry)
            adapter.basis.grad=gradient;norm=torch.nn.utils.clip_grad_norm_([adapter.basis],1.)
            if not torch.isfinite(norm):raise AdaptationFailure('Nonfinite outer gradient')
            optimizer.step();updates+=1;seen.add(ident)
            event=dict(cursor=cursor,updates=updates,id=ident,outer_loss_m=float(value),gradient_norm=float(norm),inner=trace,seconds=time.monotonic()-begin,unique_conditions=len(seen),unique_videos=len({rows[i]['job']['row']['candidate_id'] for i in seen}))
        except AdaptationFailure as exc:event=dict(cursor=cursor,updates=updates,id=ident,failure=str(exc))
        if primary:
            with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            rt.write(folder/'status.json',dict(**event,target_attempts=target,complete=False));print(json.dumps(event),flush=True)
            if run:run.log({k:v for k,v in event.items() if isinstance(v,(int,float))},step=cursor)
        milestone=cursor in plan['checkpoints']
        if cursor%4==0 or milestone:save(milestone=milestone)
        if cursor==32 and not debug_steps:
            if primary:evaluate_panel(adapter,cfg,geometry,labels,plan,cursor,folder)
            if distributed:dist.barrier()
        del ep,label
    save(final=True)
    if primary:rt.write(folder/'complete.json',dict(binding=bind,cursor=cursor,updates=updates,unique_conditions=len(seen),unique_videos=len({rows[i]['job']['row']['candidate_id'] for i in seen}),final_sha=rt.sha(folder/'final.pt'),debug=bool(debug_steps)))
    if run:run.finish()
    adapter.close()
    if distributed:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train']);p.add_argument('--variant',choices=VARIANTS,default='coverage_original');p.add_argument('--debug-steps',type=int);a=p.parse_args()
    prepare() if a.action=='prepare' else train(a.variant,a.debug_steps)
