"""Independent v2 diagnostics. Never edits v1 bindings or reads GT during adaptation."""
import sys, json, time, argparse, itertools, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from motionttt.experiments.gem import runtime as rt
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import AdaptationFailure
from motionttt.experiments.gem.inference import forbid_labels
OUT=ROOT/'assets/runs/gem_ttt_diagnosis_v2'

def write(p,x):rt.write(p,x)
def name(c):return f"{c['mode']}_lr{c['lr']:g}_shape{int(c['freeze_shape'])}_k{c['steps']}"
def plan():
    rt.verify_seal()
    groups={}
    for row in rt.rows('train'):groups.setdefault(row['job']['source_group'],[]).append(row)
    chosen=[sorted(groups[s],key=lambda r:rt.digest(r['job']['id']))[0] for s in sorted(groups,key=rt.digest)[:12]]
    configs=[dict(mode=m,lr=lr,freeze_shape=f,steps=k) for m,lr,f,k in itertools.product(['similarity','translation','full2d'],[.003,.01,.03],[False,True],[1,3])]
    p=dict(version='gem_ttt_diagnosis_v2',date='2026-10-23',train_ids=[r['job']['id'] for r in chosen],configs=configs,
        source_sha=rt.sha(Path(__file__)),old_seal_sha=rt.sha(rt.OUT/'protocol/seal.json'),
        selection='train source-equal full hidden PVE; clear degradation <=0.5mm; max two, one constrained-shape and one free-shape; fixed final step; all dev retained',
        diagnostics='train-only 3D gradient cosine; pose/orientation/beta drift; full grid includes equal-LR controls; no test selection',
        visual='preselect SHA four development cases plus two worst and two best after locked evaluation; distinguish illustrative from representative',
        no_guaranteed_positive_outcome=True)
    dest=OUT/'plan.json'
    if dest.exists():assert json.loads(dest.read_text())==p
    else:write(dest,p)
    print('planned',len(chosen),len(configs),flush=True)

class Adapter(GEMAdapter):
    def __init__(self,cfg):super().__init__(cfg);self.shape_cache={};self.freeze_shape=False
    def reconstruct(self,role,weight,full=False,differentiable=False):
        if not self.freeze_shape:return super().reconstruct(role,weight,full,differentiable)
        key=id(role)
        if key not in self.shape_cache:
            with torch.no_grad():
                raw=self.sample(role,None)
                self.shape_cache[key]=self.model.pipeline.endecoder.decode(raw['pred_x'])['betas'].detach()
        decoder=self.model.pipeline.endecoder;original=decoder.decode;fixed=self.shape_cache[key]
        def decode(x):
            result=original(x);result['betas']=fixed;return result
        decoder.decode=decode
        try:return super().reconstruct(role,weight,full,differentiable)
        finally:decoder.decode=original

def score(pred,label,geom,episode,row):
    from motionttt.experiments.gem.evaluation import metrics
    from motionttt.observations.raster_occlusion import load_mask
    full=pred['vertices_world'];sparse=geom.sparse(full);root=geom.root(sparse)
    active=load_mask(row['deployment_raster']).reshape(len(full),-1).any(1)
    boundary=np.zeros(len(full)-1,bool)
    for i in np.flatnonzero(active[1:]!=active[:-1]):boundary[max(0,i-2):min(len(boundary),i+3)]=True
    boundary=torch.from_numpy(boundary).cuda()
    valid=label['valid'].any(1)[:,None].expand(full.shape[:2])
    result=metrics(full-root[:,None],label['vertices']-label['root'][:,None],valid,label['full_hidden'],episode['timestamps'],boundary)
    return result

def save_prediction(folder,pred,episode,cfg,inp):
    arrays={k:v.detach().cpu().numpy() for k,v in pred['parameters'].items()}
    arrays.update(root_world=pred['root_world'].cpu().numpy(),joints_world=pred['joints_world'].cpu().numpy(),projected_uv=pred['uv'].cpu().numpy(),frame_ids=episode['frame_ids'].numpy(),timestamps=episode['timestamps'].numpy())
    folder.mkdir(parents=True,exist_ok=True);p=folder/'body.npz'
    np.savez_compressed(p,**arrays)
    return dict(prediction_sha256=rt.sha(p),labels_read=False,config=cfg,input_sha=inp['episode_sha256'])

def worker(stage,rank,workers):
    rt.precision();rt.verify_seal();plan=json.loads((OUT/'plan.json').read_text());assert plan['source_sha']==rt.sha(Path(__file__))
    from motionttt.experiments.gem.offline import Geometry,Labels,outer_loss
    geom=Geometry();labels=Labels(geom);a=Adapter(rt.config())
    chosen=[r for r in rt.rows('train') if r['job']['id'] in plan['train_ids']] if stage=='train' else rt.rows('development')
    configs=plan['configs'] if stage=='train' else json.loads((OUT/'selection.json').read_text())['configs']
    for row in chosen[rank::workers]:
        ident=row['job']['id'];dest=OUT/stage/'records'/f'{ident}.json'
        if dest.exists():assert json.loads(dest.read_text())['source_sha']==plan['source_sha'];continue
        start=time.monotonic();ep,inp=rt.load_episode(row)
        rec=dict(id=ident,source=row['job']['source_group'],source_sha=plan['source_sha'],input_sha=rt.sha(rt.OUT/'inputs'/ident/'receipt.json'),records=[],diagnostics={})
        if ep is None:
            write(dest,dict(**rec,status='input_failure'));continue
        a.shape_cache={};a.freeze_shape=False
        with forbid_labels(),torch.no_grad():base=a.reconstruct(ep['final'],None,full=True)
        if not torch.isfinite(base['vertices_world']).all():write(dest,dict(**rec,status='numerical_failure'));continue
        # Offline scoring is outside the label-free prediction context.
        label=labels.load(row,ep,training=(stage=='train'),full=True)
        with torch.no_grad():baseline=score(base,label,geom,ep,row)
        rec['baseline']=baseline
        for mode,lr,freeze in sorted({(c['mode'],c['lr'],c['freeze_shape']) for c in configs}):
            requested=[c for c in configs if (c['mode'],c['lr'],c['freeze_shape'])==(mode,lr,freeze)]
            maxk=max(c['steps'] for c in requested);a.freeze_shape=freeze;w=a.initial_weight();trace=[];fail=None
            for k in range(1,maxk+1):
                begin=time.monotonic()
                if not ep['supports']:fail='No reliable supports'
                if fail is None:
                    try:
                        with forbid_labels():
                            loss,details=a.support_loss(ep,w,mode)
                            g=torch.autograd.grad(loss,w)[0]
                            if not torch.isfinite(g).all():raise AdaptationFailure('Nonfinite gradient')
                        # Label-only gradient is diagnostic; never used by update.
                        key=f'{mode}_shape{int(freeze)}'
                        if stage=='train' and k==1 and key not in rec['diagnostics']:
                            p=a.reconstruct(ep['final'],w,full=True,differentiable=True)
                            gl=torch.autograd.grad(outer_loss(p,label,geom),w)[0]
                            rec['diagnostics'][key]=dict(self_norm=float(g.norm()),oracle_norm=float(gl.norm()),cosine=float(torch.nn.functional.cosine_similarity(g.flatten(),gl.flatten(),dim=0)))
                            del p,gl
                        w=(w-lr*g).detach().requires_grad_(True)
                        trace.append(dict(step=k,loss=float(loss.detach()),grad_norm=float(g.norm()),weight_norm=float(w.norm()),seconds=time.monotonic()-begin))
                        del loss,g
                    except AdaptationFailure as exc:fail=str(exc)
                cfg=next((c for c in requested if c['steps']==k),None)
                if cfg is None:continue
                with forbid_labels(),torch.no_grad():p=base if fail else a.reconstruct(ep['final'],w,full=True)
                if not torch.isfinite(p['vertices_world']).all():fail='Nonfinite prediction';p=base
                assert torch.equal(p['root_world'],base['root_world'])
                with torch.no_grad():
                    result=dict(config=cfg,name=name(cfg),metrics=score(p,label,geom,ep,row),trace=list(trace),fallback=fail,
                        drift={key:float((p['parameters'][key]-base['parameters'][key]).square().mean().sqrt()) for key in ['betas','body_pose','global_orient']},
                        output_rms_mm=float((p['vertices_world']-base['vertices_world']).square().mean().sqrt()*1000))
                if stage=='development':result['prediction']=save_prediction(OUT/'predictions'/name(cfg)/ident,p,ep,cfg,inp)
                rec['records'].append(result)
                if p is not base:del p
        write(dest,dict(**rec,status='complete',seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/1024**3))
        del base,label,ep
        print(stage,ident,'complete',round(time.monotonic()-start,1),flush=True)
    a.close();write(OUT/stage/f'worker{rank}.complete.json',dict(rank=rank,complete=True,source_sha=plan['source_sha']))

def summarize(stage):
    plan=json.loads((OUT/'plan.json').read_text());records=[json.loads(p.read_text()) for p in (OUT/stage/'records').glob('*.json')]
    expected=plan['train_ids'] if stage=='train' else [r['job']['id'] for r in rt.rows('development')]
    assert {r['id'] for r in records}==set(expected)
    configs=plan['configs'] if stage=='train' else json.loads((OUT/'selection.json').read_text())['configs'];summaries=[]
    for cfg in configs:
        groups={};pairs=[]
        for r in records:
            rr=next((x for x in r['records'] if x['name']==name(cfg)),None)
            if rr is None:continue
            vals={k:rr['metrics'][k] for k in ['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s']}
            if any(v is None for v in vals.values()):continue
            gains={k:r['baseline'][k]-v for k,v in vals.items()};groups.setdefault(r['source'],[]).append(gains);pairs.append(dict(id=r['id'],**gains))
        means={k:float(np.mean([np.mean([v[k] for v in group]) for group in groups.values()])) for k in ['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s']}
        h=np.array([np.mean([x['pve_h_mm'] for x in group]) for group in groups.values()]);rng=np.random.default_rng(20261023)
        ci=np.percentile(h[rng.integers(len(h),size=(10000,len(h)))].mean(1),[2.5,97.5]).tolist()
        summaries.append(dict(name=name(cfg),config=cfg,gains=means,hidden_ci95=ci,source_win_rate=float((h>0).mean()),conditions=len(pairs),pairs=pairs))
    write(OUT/stage/'summary.json',dict(total=len(records),results=summaries))
    if stage=='train':
        candidates=[]
        for freeze in [False,True]:
            pool=[s for s in summaries if s['config']['freeze_shape']==freeze and s['gains']['pve_clear_mm']>=-.5]
            if pool:candidates.append(max(pool,key=lambda s:(s['gains']['pve_h_mm'],-s['config']['steps'],-s['config']['lr'])))
        assert candidates,'No eligible candidate; retain negative summary and stop'
        target=OUT/'selection.json';value=dict(configs=[c['config'] for c in candidates],selection='train only',train_summary_sha=rt.sha(OUT/stage/'summary.json'))
        if target.exists():assert json.loads(target.read_text())==value
        else:write(target,value)
    print(json.dumps([{k:v for k,v in s.items() if k!='pairs'} for s in summaries],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','worker','summarize']);p.add_argument('--stage',default='train');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    if args.action=='plan':plan()
    elif args.action=='worker':worker(args.stage,args.rank,args.workers)
    else:summarize(args.stage)
