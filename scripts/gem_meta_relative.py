"""Finite paired GENMO Meta study: balanced outer loss versus relative Clear degradation."""
import argparse,collections,concurrent.futures,json,os,sys,time,types,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import torch.distributed as dist
import gem_meta_budget as previous
from motionttt.experiments.gem import runtime as rt
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.objectives import aligned_recovery
OLD=previous.OUT;OUT=ROOT/'assets/runs/gem_meta_relative_v1'
JOBS={f'relative_v1_{mode}{seed}':dict(mode=mode,seed=seed,target=64,parent=None)
      for seed in [11,29] for mode in ['hv','relative']}
METHODS=['g0','fixed_visible',*JOBS]
METRICS=previous.METRICS
read=previous.read

def clone(fn,**kw):return types.FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__)
def files():
    x=previous.files()
    for n in ['scripts/gem_meta_relative.py','scripts/run_gem_meta_relative.py','scripts/render_gem_meta_relative.py']:
        x[n]=rt.sha(ROOT/n)
    return x
def bound():
    p=read(OUT/'plan.json');previous.bound();rt.verify_seal()
    assert p['source_hashes']==files() and p['parent_plan_sha']==rt.sha(OLD/'plan.json')
    return p
def checkpoint(name):
    return None if name in ['g0','fixed_visible'] else OUT/'training'/name/'final.pt'
def prepare():
    previous.bound();rt.verify_seal();old=read(OLD/'plan.json')
    train={r['job']['id']:r for r in rt.rows('train')};pool=old['training_pool_first64']
    groups={}
    for i in sorted(pool,key=rt.digest):groups.setdefault(train[i]['job']['source_group'],[]).append(i)
    diag=[]
    for j in range(64):
        for k in sorted(groups,key=rt.digest):
            if j<len(groups[k]):diag.append(groups[k][j])
            if len(diag)>=12:break
        if len(diag)>=12:break
    development=rt.rows('development');dg={}
    for r in sorted(development,key=lambda r:rt.digest(r['job']['id'])):
        dg.setdefault(r['job']['source_group'],[]).append(r['job']['id'])
    panel=[]
    for k in sorted(dg,key=rt.digest):
        panel.extend(dg[k][:2])
        if len(panel)>=48:break
    now=time.time()
    p=dict(version='gem_meta_relative_v1',date='2026-10-25',started=now,deadline=now+4*3600,
      training_deadline=now+9900,source_commit=os.popen('git rev-parse HEAD').read().strip(),
      source_hashes=files(),parent_plan_sha=rt.sha(OLD/'plan.json'),seal_sha=rt.sha(rt.OUT/'protocol/seal.json'),
      online_sha=rt.sha(rt.OUT/'protocol/online.json'),jobs=JOBS,
      schedules={str(seed):old['schedules'][str(seed)][:64] for seed in [11,29]},
      development_ids=old['development_ids'],diagnostic_train_ids=diag,matched_development_ids=panel[:48],
      visual_representatives=old['visual_representatives'],
      outer=dict(hv='0.5 E_H + 0.5 E_Clear',relative='0.5 E_H + 0.5 relu(E_Clear - frozen_E_Clear)'),
      baseline='Same deployment input, fixed noise and root, W=0, frozen backbone; cached only in offline training',
      online='same similarity recovery plus raw visible residual lambda1; K3 SGD LR0.03; no clipping/Cap; full50 FP32',
      diagnostics='recover/visible gradients at W0 versus hidden/Clear 3D diagnostic directions; labels never choose deployment updates',
      strength_matching='Global LR per basis from training median one-step support UV RMS ratio to fixed; clamp [0.003,0.3]; no development labels for calibration',
      majority='Report strict >0.001mm wins and >=0.1mm bins, sources and conditions separately; ties/fallbacks retained; no minimum-gain promotion gate',
      comparisons=[(f'relative_v1_relative{s}',f'relative_v1_hv{s}') for s in [11,29]],
      limits=['observed development only','64-step diagnostic, not convergence','two training orders, same orthogonal A0',
              'relative regional mean penalty is not a guarantee on each point or unseen sample','not bounded Meta training'])
    assert len(pool)==64 and len(diag)>0 and len(panel)>=24
    if (OUT/'plan.json').exists():raise RuntimeError('Existing plan; inspect running executor instead of duplicating')
    rt.write(OUT/'plan.json',p);print(json.dumps(dict(jobs=list(JOBS),diagnostics=len(diag),matched=len(panel[:48]),deadline=p['deadline'])),flush=True)

def baseline_clear(a,ep,label,geometry):
    def fingerprint(x):
        if isinstance(x,torch.Tensor):
            z=x.detach().cpu().contiguous()
            return dict(shape=list(z.shape),dtype=str(z.dtype),sha=hashlib.sha256(z.numpy().tobytes()).hexdigest())
        if isinstance(x,dict):return {k:fingerprint(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [fingerprint(v) for v in x]
        if isinstance(x,np.ndarray):return dict(shape=list(x.shape),dtype=str(x.dtype),sha=hashlib.sha256(x.tobytes()).hexdigest())
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,(torch.device,torch.dtype,Path)):return str(x)
        if isinstance(x,(str,int,float,bool,type(None))):return x
        raise TypeError('Unsupported role fingerprint type: '+type(x).__name__)
    role_sha=rt.digest(fingerprint(ep['final']))
    ident=rt.digest(dict(role_sha=role_sha,label_sha=label['label_sha256']))
    q=OUT/'training_baselines'/(ident+'.json')
    binding=dict(role_sha=role_sha,label_sha=label['label_sha256'],config_sha=rt.sha(ROOT/'configs/backbones/gem.json'),
                 plan_sha=rt.sha(OUT/'plan.json'),geometry=geometry.binding)
    if q.exists():
        rec=read(q);assert rec['binding']==binding;return rec['clear_m']
    with forbid_labels(),torch.no_grad():pred=a.reconstruct(ep['final'],None,full=True)
    with torch.no_grad():h,c,_=previous.old.region_errors(pred,label,geometry)
    rec=dict(binding=binding,hidden_m=float(h),clear_m=float(c),prediction_label_free=True)
    rt.write(q,rec);del pred
    return rec['clear_m']

def meta_function(mode):
    from motionttt.experiments.gem.training import recomputed_meta_gradient
    def gradient(a,ep,cfg,label,geometry):
        rank=dist.get_rank() if dist.is_initialized() else 0
        base=None;err=None
        if rank==0:
            try:base=baseline_clear(a,ep,label,geometry)
            except Exception as exc:err=repr(exc)
        if dist.is_initialized():
            ok=torch.tensor(int(err is None),device='cuda');dist.broadcast(ok,0)
            if not bool(ok):raise AdaptationFailure('Frozen reference cache failed: '+str(err))
        elif err:raise AdaptationFailure(err)
        info={}
        def objective(pred,target,geom):
            h,c,_=previous.old.region_errors(pred,target,geom);b=c.new_tensor(base)
            gap=c-b
            info.update(hidden_m=float(h.detach()),clear_m=float(c.detach()),frozen_clear_m=base,
                        clear_change_m=float(gap.detach()),hinge_active=bool(gap.detach()>0))
            return .5*h+.5*(torch.relu(gap) if mode=='relative' else c)
        f=clone(recomputed_meta_gradient,outer_loss=objective)
        value,trace,g=f(a,ep,cfg,label,geometry)
        if rank==0:trace[-1]['outer_diagnostics']=info
        return value,trace,g
    return gradient

def train(name):
    p=bound()
    shim=types.SimpleNamespace(Adapter=previous.old.Adapter,meta_function=meta_function)
    f=clone(previous.train,OUT=OUT,JOBS=JOBS,bound=bound,old=shim)
    return f(name)
def infer(name,rank,workers):
    return clone(previous.infer,OUT=OUT,JOBS=JOBS,bound=bound,checkpoint=checkpoint)(name,rank,workers)
def evaluate(name,rank,workers):
    return clone(previous.evaluate,OUT=OUT,bound=bound)(name,rank,workers)
def reuse():
    p=bound();counts={}
    for name in ['g0','fixed_visible']:
        counts[name]=0
        for ident in p['development_ids']:
            src=OLD/'evaluation'/name/(ident+'.json');rec=read(src)
            dest=OUT/'evaluation'/name/(ident+'.json')
            rec=dict(rec,reused_from=str(src),source_record_sha=rt.sha(src))
            if dest.exists():assert read(dest)==rec
            else:rt.write(dest,rec)
            pred=OLD/'predictions'/name/ident/'body.npz'
            if pred.exists():
                target=OUT/'predictions'/name/ident/'body.npz';target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():os.link(pred,target)
                assert rt.sha(target)==rt.sha(pred)
            counts[name]+=1
    rt.write(OUT/'reuse.json',dict(counts=counts,plan_sha=rt.sha(OUT/'plan.json')))

def summarize():
    p=bound();by={n:{i:read(OUT/'evaluation'/n/(i+'.json')) for i in p['development_ids']} for n in METHODS}
    common=[i for i in p['development_ids'] if all(all(by[n][i].get('metrics',{}).get(k) is not None and np.isfinite(by[n][i]['metrics'][k]) for k in METRICS) for n in METHODS)]
    groups={}
    for i in common:groups.setdefault(by['g0'][i]['source'],[]).append(i)
    rng=np.random.default_rng(20261025)
    def contrast(a,b,k):
        vals=np.array([np.mean([by[b][i]['metrics'][k]-by[a][i]['metrics'][k] for i in ids]) for src,ids in sorted(groups.items())])
        cases=np.array([by[b][i]['metrics'][k]-by[a][i]['metrics'][k] for i in common])
        boot=vals[rng.integers(len(vals),size=(10000,len(vals)))].mean(1)
        return dict(gain=float(vals.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
          source_wins=int((vals>.001).sum()),sources=len(vals),condition_wins=int((cases>.001).sum()),conditions=len(cases),
          gains_over01=int((cases>=.1).sum()),losses_over01=int((cases<=-.1).sum()),near_zero=int((np.abs(cases)<.1).sum()),
          median=float(np.median(cases)),by_source=dict(zip(sorted(groups),vals.tolist())))
    result={}
    for n in METHODS:
        metrics={k:dict(mean=float(np.mean([np.mean([by[n][i]['metrics'][k] for i in ids]) for ids in groups.values()])),
          vs_g0=contrast(n,'g0',k),vs_fixed=contrast(n,'fixed_visible',k)) for k in METRICS}
        deg=np.array([by[n][i]['metrics']['pve_h_mm']-by['g0'][i]['metrics']['pve_h_mm'] for i in common])
        metrics['tail']=dict(over5_count=int((deg>5).sum()),conditions=len(common),p95=float(np.percentile(deg,95)),worst=float(deg.max()),
          worst_ids=[common[j] for j in np.argsort(-deg)[:2]])
        result[n]=dict(metrics=metrics,fallbacks=sum(bool(r.get('fallback',r.get('fallback_reason'))) for r in by[n].values()),
          statuses=dict(collections.Counter(r['status'] for r in by[n].values())),checkpoint_sha=rt.sha(checkpoint(n)) if checkpoint(n) else None)
    comparisons={a+'_vs_'+b:{k:contrast(a,b,k) for k in METRICS} for a,b in p['comparisons']}
    rt.write(OUT/'summary.json',dict(plan_sha=rt.sha(OUT/'plan.json'),results=result,comparisons=comparisons,
       common_conditions=len(common),sources=len(groups),excluded=[i for i in p['development_ids'] if i not in common],
       majority_scope='observed development, no confidence guarantee from raw win fractions',intervals='10k source bootstrap; exploratory'))
    print(json.dumps({n:dict(hidden=r['metrics']['pve_h_mm']['mean'],clear=r['metrics']['pve_clear_mm']['mean']) for n,r in result.items()}),flush=True)

def component_gradients(a,ep,w):
    gm=torch.zeros_like(w);gb=torch.zeros_like(w);losses=[];details=[]
    for support in ep['supports']:
        pred=a.reconstruct(support['role'],w,differentiable=True)
        args=(pred['uv'],ep['target_uv'].cuda(),ep['target_confidence'].cuda())
        anchors=support['anchors'].cuda();mask=support['target_mask'].cuda()
        rec,diag=aligned_recovery(*args,anchors,mask,ep['image_size'].cuda(),'similarity')
        vis,_=aligned_recovery(*args,torch.zeros_like(anchors),anchors,ep['image_size'].cuda(),'full2d')
        gm+=torch.autograd.grad(rec,w,retain_graph=True)[0].detach()/len(ep['supports'])
        gb+=torch.autograd.grad(vis,w)[0].detach()/len(ep['supports'])
        losses.append([float(rec.detach()),float(vis.detach())])
        details.append(dict(**diag,target_conf_mean=float(ep['target_confidence'][support['target_mask']].mean()),
                            anchor_conf_mean=float(ep['target_confidence'][support['anchors']].mean())))
        del pred,rec,vis
    return gm,gb,losses,details

def diagnostic(rank,workers):
    p=bound();rt.precision()
    from motionttt.experiments.gem.offline import Geometry,Labels
    g=Geometry();labels=Labels(g);a=previous.old.Adapter(rt.config(),1.)
    lookup={r['job']['id']:r for r in rt.rows('train')}
    bases={'fixed':a.basis.detach().clone()}
    for name in ['relative_v1_hv11','relative_v1_relative11']:
        cp=checkpoint(name);assert read(cp.with_suffix('.complete.json'))['sha256']==rt.sha(cp)
        bases[name]=torch.load(cp,map_location='cpu',weights_only=False)['basis'].cuda()
    for ident in p['diagnostic_train_ids'][rank::workers]:
        q=OUT/'diagnostics/records'/(ident+'.json')
        if q.exists():continue
        row=lookup[ident];ep,inp=rt.load_episode(row);lab=labels.load(row,ep,training=True);values={}
        for name,A in bases.items():
            a.basis=A;w=a.initial_weight()
            with forbid_labels():gm,gb,losses,details=component_gradients(a,ep,w)
            pred=a.reconstruct(ep['final'],w,full=True,differentiable=True);h,c,_=previous.old.region_errors(pred,lab,g)
            gh=torch.autograd.grad(h,w,retain_graph=True)[0].detach();gc=torch.autograd.grad(c,w)[0].detach()
            vecs=dict(recover=gm,visible=gb,combined=gm+gb,hidden=gh,clear=gc)
            cosine=lambda x,y:float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0))
            with forbid_labels(),torch.no_grad():
                before=[a.reconstruct(s['role'],None)['uv'] for s in ep['supports']]
                moved=w-.03*(gm+gb)
                after=[a.reconstruct(s['role'],moved)['uv'] for s in ep['supports']]
                delta=torch.cat([((x-y)/ep['image_size'].cuda()[:,None])[s['anchors'].cuda()|s['target_mask'].cuda()].flatten() for x,y,s in zip(after,before,ep['supports'])])
                rms=float(delta.square().mean().sqrt())
            gp=OUT/'diagnostics/gradients'/name/(ident+'.pt');gp.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(gradient=(gm+gb).cpu(),before_uv=[x.cpu() for x in before]),gp)
            values[name]=dict(gradient_file=str(gp),gradient_sha=rt.sha(gp),norms={k:float(v.norm()) for k,v in vecs.items()},
                cosines={x+'_to_'+y:cosine(vecs[x],vecs[y]) for x in ['recover','visible','combined'] for y in ['hidden','clear']},
                recover_visible_cos=cosine(gm,gb),support_losses=losses,support_details=details,support_uv_rms=rms,
                labels_used_only_for_diagnostics=True)
            del pred,h,c,gm,gb,gh,gc,vecs,w
        rt.write(q,dict(id=ident,source=row['job']['source_group'],values=values,input_sha=inp['episode_sha256'],plan_sha=rt.sha(OUT/'plan.json')))
    a.close()

def calibrate():
    p=bound();rows=[read(OUT/'diagnostics/records'/(i+'.json')) for i in p['diagnostic_train_ids']]
    names=list(rows[0]['values']);rms={n:float(np.median([r['values'][n]['support_uv_rms'] for r in rows])) for n in names}
    rates={n:float(np.clip(.03*rms['fixed']/max(rms[n],1e-12),.003,.3)) for n in names}
    rt.write(OUT/'diagnostics/calibration.json',dict(plan_sha=rt.sha(OUT/'plan.json'),median_rms=rms,rates=rates,
        ids=p['diagnostic_train_ids'],diagnostic_only=True,no_development_labels=True))

def matched(name,rank,workers):
    p=bound();cal=read(OUT/'diagnostics/calibration.json');rt.precision();a=previous.old.Adapter(rt.config(),1.)
    if name!='fixed':
        a.basis=torch.load(checkpoint(name),map_location='cpu',weights_only=False)['basis'].cuda()
    cfg=read(rt.OUT/'protocol/online.json');cfg=dict(cfg,inner_lr=cal['rates'][name])
    lookup={r['job']['id']:r for r in rt.rows('development')}
    from gem_ttt_diagnosis import save_prediction
    with forbid_labels():
        for ident in p['matched_development_ids'][rank::workers]:
            q=OUT/'matched/inference'/name/(ident+'.json')
            if q.exists():continue
            ep,inp=rt.load_episode(lookup[ident])
            if ep is None:rt.write(q,dict(id=ident,status='input_failure',labels_read=False));continue
            fail=None
            try:
                w,trace=adapt_episode(a,ep,cfg)
                with torch.no_grad():pred=a.reconstruct(ep['final'],w)
            except AdaptationFailure as exc:
                fail=str(exc);trace=[]
                with torch.no_grad():pred=a.reconstruct(ep['final'],None)
            pred={k:v for k,v in pred.items()}
            with np.load(rt.OUT/'predictions/g0'/ident/'body.npz') as z:
                baseline_root=z['root_world'].copy();assert np.abs(pred['root_world'].detach().cpu().numpy()-baseline_root).max()<=1e-6
            pred['root_world']=torch.from_numpy(baseline_root).cuda()
            result=save_prediction(OUT/'matched/predictions'/name/ident,pred,ep,cfg,inp)
            rt.write(q,dict(id=ident,status='complete',labels_read=False,fallback=fail,trace=trace,prediction=result,
                         source=lookup[ident]['job']['source_group'],calibration_sha=rt.sha(OUT/'diagnostics/calibration.json')))
            del pred
    a.close()


def verify_calibration(rank,workers):
    p=bound();cal=read(OUT/'diagnostics/calibration.json');rt.precision()
    a=previous.old.Adapter(rt.config(),1.);lookup={r['job']['id']:r for r in rt.rows('train')}
    for ident in p['diagnostic_train_ids'][rank::workers]:
        q=OUT/'diagnostics/verified_rms'/(ident+'.json')
        if q.exists():continue
        ep,_=rt.load_episode(lookup[ident]);rec=read(OUT/'diagnostics/records'/(ident+'.json'));out={}
        for name in ['relative_v1_hv11','relative_v1_relative11']:
            a.basis=torch.load(checkpoint(name),map_location='cpu',weights_only=False)['basis'].cuda()
            item=rec['values'][name];assert rt.sha(item['gradient_file'])==item['gradient_sha']
            state=torch.load(item['gradient_file'],map_location='cpu',weights_only=True)
            with forbid_labels(),torch.no_grad():
                w=-cal['rates'][name]*state['gradient'].cuda()
                after=[a.reconstruct(s['role'],w)['uv'] for s in ep['supports']]
                deltas=torch.cat([((x-y.cuda())/ep['image_size'].cuda()[:,None])[s['anchors'].cuda()|s['target_mask'].cuda()].flatten()
                                  for x,y,s in zip(after,state['before_uv'],ep['supports'])])
                rms=float(deltas.square().mean().sqrt())
            out[name]=dict(rms=rms,ratio_to_fixed=rms/max(rec['values']['fixed']['support_uv_rms'],1e-12),
                          lr=cal['rates'][name],calibration_sha=rt.sha(OUT/'diagnostics/calibration.json'))
        rt.write(q,dict(id=ident,values=out))
    a.close()

def matched_evaluate(name,rank,workers):
    from motionttt.experiments.gem.offline import Geometry,Labels
    from motionttt.experiments.gem.evaluation import body_model
    from gem_ttt_diagnosis import score
    p=bound();rt.precision();g=Geometry();labels=Labels(g);body=body_model()
    lookup={r['job']['id']:r for r in rt.rows('development')}
    for ident in p['matched_development_ids'][rank::workers]:
        q=OUT/'matched/evaluation'/name/(ident+'.json')
        if q.exists():continue
        rec=read(OUT/'matched/inference'/name/(ident+'.json'));assert rec['labels_read'] is False
        if rec['status']!='complete':rt.write(q,rec);continue
        ep,_=rt.load_episode(lookup[ident]);label=labels.load(lookup[ident],ep,full=True)
        path=OUT/'matched/predictions'/name/ident/'body.npz';assert rt.sha(path)==rec['prediction']['prediction_sha256']
        with np.load(path) as z:
            assert np.array_equal(z['frame_ids'],ep['frame_ids'].numpy())
            params={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
        with torch.no_grad():
            v=body(**params).vertices;T=ep['final']['T_camera_from_world'].cuda()
            v=torch.einsum('tnc,tcd->tnd',v-T[:,None,:3,3],T[:,:3,:3])
            rec['metrics']=score(dict(vertices_world=v),label,g,ep,lookup[ident])
        rec['offline_evaluation_only']=True;rt.write(q,rec)

def smoke():
    p=bound();rt.precision()
    from motionttt.experiments.gem.training import recomputed_meta_gradient
    class Toy:
        def __init__(self):self.basis=torch.nn.Parameter(torch.randn(4,2,dtype=torch.float64)*.2)
        def initial_weight(self):return torch.zeros(4,2,dtype=torch.float64,requires_grad=True)
        def reconstruct(self,role,w,**kw):return dict(vertices_world=torch.tanh(role['x']+torch.sin((role['x']@self.basis)@w.T))[...,:3])
        def support_loss(self,ep,w,mode):
            return torch.stack([(self.reconstruct(v,w)['vertices_world'][...,:2]-v['y']).square().mean() for v in ep['supports']]).mean(),[]
    torch.manual_seed(17);a=Toy()
    ep=dict(contains_labels=False,supports=[dict(x=torch.randn(2,11,4,dtype=torch.float64),y=torch.randn(2,11,2,dtype=torch.float64)) for _ in range(2)],
            final=dict(x=torch.randn(2,11,4,dtype=torch.float64)))
    target=torch.randn(2,11,3,dtype=torch.float64)
    cfg=dict(inner_steps=3,inner_lr=.07,inner_clip=None,loss_mode='similarity');reports=[]
    for baseline in [0.,100.]:
        def obj(pred,label,geometry):
            e=(pred['vertices_world']-target).square().sum(-1)
            return .5*e[:,:5].mean()+.5*torch.relu(e[:,5:].mean()-baseline)
        w,_=adapt_episode(a,ep,cfg,meta=True);v=obj(a.reconstruct(ep['final'],w),None,None);ref=torch.autograd.grad(v,a.basis)[0]
        value,_,actual=clone(recomputed_meta_gradient,outer_loss=obj)(a,ep,cfg,None,None)
        err=float((actual-ref).abs().max());assert torch.allclose(actual,ref,atol=1e-11,rtol=1e-10)
        reports.append(dict(baseline=baseline,max_abs=err))
    a=previous.old.Adapter(rt.config(),1.);row=next(r for r in rt.rows('train') if r['job']['id']==p['schedules']['11'][0]);ep,_=rt.load_episode(row)
    with forbid_labels(),torch.no_grad():
        x=a.reconstruct(ep['final'],None);y=a.reconstruct(ep['final'],a.initial_weight())
    dif={k:float((x['parameters'][k]-y['parameters'][k]).abs().max()) for k in x['parameters']}
    assert max(dif.values())<1e-6 and torch.equal(x['root_world'],y['root_world'])
    assert all(not x.requires_grad for x in a.model.parameters())
    a.close();rt.write(OUT/'smoke.json',dict(complete=True,hinge_active_and_inactive_second_order=reports,zero_weight_max_diffs=dif,
             inference_labels_forbidden=True,backbone_frozen=True,plan_sha=rt.sha(OUT/'plan.json')))
    print('Smoke passed',reports,dif,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','infer','evaluate','reuse','summarize','diagnostic','calibrate','matched','matched_evaluate','verify_calibration','smoke'])
    p.add_argument('--name');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);x=p.parse_args()
    if x.action in ['prepare','reuse','summarize','calibrate','smoke']:globals()[x.action]()
    elif x.action=='train':train(x.name)
    elif x.action in ['diagnostic','verify_calibration']:globals()[x.action](x.rank,x.workers)
    else:globals()[x.action](x.name,x.rank,x.workers)

