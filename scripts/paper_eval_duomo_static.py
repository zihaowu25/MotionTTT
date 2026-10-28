"""Strict accepted-episode-matched DuoMo Static controls for paper evaluation.

Frozen A0 and backbone; a shared W is learned offline. The sequence is taken
from actual successful Meta-Historical updates, never resampled or selected by
new evaluation results. Historical files remain untouched.
"""
import argparse, copy, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ['MOTIONTTT_POSE_RUN']='formal_paper_20261009_v2'
import numpy as np
import torch
import export_demo_duomo as demo
from motionttt.pose_recovery import runtime as rt
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.engine import final_training_prediction
from motionttt.paths import rebase_dataset_references
from motionttt.runtime import sha256_file as sha
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1/controls/duomo_static'
TARGET=1024;SEEDS=[11,29,47]
read=lambda p:json.loads(Path(p).read_text())

def tensor_sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():bound();return
    parent,migration=demo.demo_gate(rt);sources={};schedules={};old_static={}
    for seed in SEEDS:
        cp=rt.OUT/'training'/f'similarity_historical_seed{seed}_n1024/final.pt'
        rec=read(cp.parent/'receipt.json');assert rec['complete'] and rec['optimizer_updates']==TARGET and rec['checkpoint_sha256']==sha(cp)
        st=torch.load(cp,map_location='cpu',weights_only=False)
        ids=[r['condition_id'] for r in st['trace'] if r['optimizer_updated']];assert len(ids)==TARGET
        schedules[str(seed)]=ids
        sources[str(seed)]=dict(path=str(cp),sha256=sha(cp),receipt_sha256=sha(cp.parent/'receipt.json'))
        old=rt.OUT/'training'/f'static_historical_seed{seed}_n1024/final.pt'
        state=torch.load(old,map_location='cpu',weights_only=False)
        prior=[r['condition_id'] for r in state['trace'] if r['optimizer_updated']]
        old_static[str(seed)]=dict(path=str(old),sha256=sha(old),accepted_sequence_matches=ids==prior,
                                  first_difference=next((i for i,(a,b) in enumerate(zip(ids,prior)) if a!=b),None))
    p=dict(version='paper_evaluation_20261029_duomo_static_v2_smoke_guard',target=TARGET,seeds=SEEDS,script_sha256=sha(__file__),
           parent_plan_sha256=sha(rt.OUT/'plan.json'),parent_index_sha256=sha(rt.OUT/'episode_index.json'),
           parent_labels_sha256=sha(rt.OUT/'offline_labels.json'),migration=migration,
           schedules=schedules,schedule_sha256={s:rt.digest(v) for s,v in schedules.items()},
           source_meta=sources,old_static=old_static,configs={str(s):rt.config('static_historical',s,TARGET) for s in SEEDS},
           objective='Same Hidden-only smoothed root-centered595 outer as Meta, A0 fixed and W shared offline',
           selection='Exact successful1024 Meta episode sequence per seed; no skip/resampling or performance-dependent stopping')
    rt.write(OUT/'plan.json',p);rt.write(OUT/'status.json',dict(stage='prepared',complete=False))
    print('PREPARED_DUOMO_STATIC',flush=True)

def bound():
    p=read(OUT/'plan.json');parent,migration=demo.demo_gate(rt)
    assert p['script_sha256']==sha(__file__)
    for key,fn in [('parent_plan_sha256','plan.json'),('parent_index_sha256','episode_index.json'),('parent_labels_sha256','offline_labels.json')]:assert p[key]==sha(rt.OUT/fn)
    assert p['migration']==migration
    return p,parent

def binding(seed):
    p,_=bound()
    return dict(plan_sha256=p['parent_plan_sha256'],index_sha256=p['parent_index_sha256'],labels_manifest_sha256=p['parent_labels_sha256'],
                control_plan_sha256=sha(OUT/'plan.json'),source_sha256=p['script_sha256'],seed=seed,target=TARGET,
                accepted_order_sha256=p['schedule_sha256'][str(seed)],meta_checkpoint_sha256=p['source_meta'][str(seed)]['sha256'])

def labels(row,ep):
    from motionttt.data.clip_dataset import load_motion_labels
    from motionttt.losses.observation_recovery import project_world
    from motionttt.observations.raster_occlusion import load_mask,points_in_raster
    record=read(rt.OUT/'offline_labels.json')[row['job']['row']['candidate_id']]
    assert record['split']=='train'
    record=rebase_dataset_references(record);assert sha(record['labels'])==record['labels_sha256']
    lab=load_motion_labels(record['labels'],ep.targets.frame_ids.cpu()).to('cuda')
    uv,_,legal=project_world(lab.mesh_world,ep.targets)
    row=rebase_dataset_references(row)
    hidden=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))
    mask=hidden&legal&lab.label_valid&ep.targets.frame_valid[:,None]
    assert mask.any(),'Strict accepted Meta episode unexpectedly has no hidden labels'
    return lab.mesh_world-lab.root_world[:,None],mask

def save(path,a,w,opt,bind,cursor,trace,initial,final=False):
    state=dict(config=rt.config('static_historical',bind['seed'],TARGET),binding=bind,step=cursor,updates=cursor,
               basis=a.basis.detach().cpu(),static=w.detach().cpu(),optimizer=opt.state_dict(),trace=trace,
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),initial_basis_sha256=initial,final=final)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial');torch.save(state,tmp);os.replace(tmp,path)
    rt.write(path.with_suffix('.json'),dict(complete=True,sha256=sha(path),updates=cursor,final=final,binding=bind))

def restore(path,a,w,opt,bind):
    assert sha(path)==read(path.with_suffix('.json'))['sha256']
    s=torch.load(path,map_location='cpu',weights_only=False);assert s['binding']==bind and s['updates']==s['step']
    assert torch.isfinite(s['basis']).all() and torch.isfinite(s['static']).all()
    a.basis.data.copy_(s['basis'].cuda());w.data.copy_(s['static'].cuda());opt.load_state_dict(s['optimizer'])
    torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state(s['cuda_rng'])
    return s

def frozen(a):return {(name,k):(v.data_ptr(),v._version,v.requires_grad) for name,net in [('camera',a.provider.model.cs_model),('world',a.provider.model.ws_model)] for k,v in net.named_parameters()}
def check_frozen(a,state):
    assert all((v.data_ptr(),v._version,v.requires_grad)==state[name,k] and v.grad is None for name,net in [('camera',a.provider.model.cs_model),('world',a.provider.model.ws_model)] for k,v in net.named_parameters())

def setup(seed):
    torch.cuda.set_device(0);p,parent=bound();a=demo.make_adapter(rt,parent);rt.strict_precision()
    assert not a.basis.requires_grad
    w=torch.nn.Parameter(a.initial_weight().detach());opt=torch.optim.Adam([w],lr=3e-4)
    rows={r['job']['id']:r for r in read(rt.OUT/'episode_index.json')}
    assert all(i in rows and rows[i]['job']['split']=='train' for i in p['schedules'][str(seed)])
    return p,a,w,opt,rows

def step(a,w,opt,row):
    ep,cache=load_inputs(row);assert ep.labels is None
    target,mask=labels(row,ep);opt.zero_grad(set_to_none=True)
    with demo.no_labels():pred=final_training_prediction(a,cache['final'],w)
    expected=torch.einsum('n,tnc->tc',cache['final']['root_weights'],cache['final']['baseline_mesh'])
    assert torch.equal(pred.root_world,expected)
    loss=(torch.sqrt((pred.centered_mesh-target).square().sum(-1)+1e-6)-.001)[mask].mean()
    loss.backward();assert w.grad is not None and torch.isfinite(w.grad).all() and torch.isfinite(loss)
    norm=torch.nn.utils.clip_grad_norm_([w],1.);assert torch.isfinite(norm)
    opt.step();assert torch.isfinite(w).all()
    return float(loss.detach()),float(norm)

def smoke():
    p,a,w,opt,rows=setup(11);bind=dict(binding(11),preflight=True);initial=tensor_sha(a.basis);state=frozen(a)
    row=rows[p['schedules']['11'][0]];ep,cache=load_inputs(row)
    with demo.no_labels():
        baseline,_=a.generate(cache['final'],a.initial_weight())
        zero=final_training_prediction(a,cache['final'],w)
        assert torch.equal(baseline.root_world,zero.root_world)
        assert torch.equal(baseline.mesh_world,zero.mesh_world)
    del baseline,zero,ep,cache
    step(a,w,opt,row);q=OUT/'preflight/resume.pt';save(q,a,w,opt,bind,1,[],initial)
    probe=(torch.rand(8),torch.rand(8,device='cuda'));step(a,w,opt,row);expected=w.detach().clone();expected_opt=copy.deepcopy(opt.state_dict())
    restore(q,a,w,opt,bind);after=(torch.rand(8),torch.rand(8,device='cuda'));assert all(torch.equal(x,y) for x,y in zip(probe,after))
    step(a,w,opt,row);difference=float((w-expected).abs().max());assert torch.allclose(w,expected,atol=2e-7,rtol=2e-6)
    for k,v in expected_opt['state'].items():
        for key,x in v.items():
            if torch.is_tensor(x):assert torch.allclose(x,opt.state_dict()['state'][k][key],atol=2e-7,rtol=2e-6)
    check_frozen(a,state);assert tensor_sha(a.basis)==initial
    rt.write(OUT/'preflight/smoke.json',dict(complete=True,zero_exact=True,root_exact=True,optimizer_resume=True,rng_resume=True,basis_frozen=True,
                                          frozen_unchanged=True,resume_max_abs=difference))
    a.close()

def train(seed):
    p,a,w,opt,rows=setup(seed);assert read(OUT/'preflight/smoke.json')['complete']
    folder=OUT/'training'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);latest=folder/'latest.pt'
    bind=binding(seed);initial=tensor_sha(a.basis);state=frozen(a);cursor=0;trace=[];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if latest.exists():
        s=restore(latest,a,w,opt,bind);cursor=s['updates'];trace=s['trace'];assert s['initial_basis_sha256']==initial
    stop=[False]
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *args:stop.__setitem__(0,True))
    started=time.monotonic()
    try:
        while cursor<TARGET and not stop[0]:
            ident=p['schedules'][str(seed)][cursor];begin=time.monotonic();loss,norm=step(a,w,opt,rows[ident]);cursor+=1
            check_frozen(a,state);assert tensor_sha(a.basis)==initial
            event=dict(updates=cursor,effective_updates=cursor,step=cursor,condition_id=ident,optimizer_updated=True,loss_m=loss,
                       outer_gradient_norm=norm,seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/1024**3)
            trace.append(event)
            with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            rt.write(folder/'status.json',dict(**event,target=TARGET,complete=False));print(json.dumps(event),flush=True)
            if cursor%16==0:save(latest,a,w,opt,bind,cursor,trace,initial)
        complete=cursor==TARGET;save(latest,a,w,opt,bind,cursor,trace,initial)
        if complete:save(folder/'final.pt',a,w,opt,bind,cursor,trace,initial,True)
        rec=dict(complete=complete,debug_only=False,config=rt.config('static_historical',seed,TARGET),binding=bind,
                 optimizer_updates=cursor,presentations=cursor,requested_optimizer_updates=TARGET,seconds=time.monotonic()-started,
                 checkpoint_sha256=sha(folder/'final.pt') if complete else None,frozen_backbone_unchanged=True,exact_meta_accepted_order=True)
        rt.write(folder/'receipt.json',rec);rt.write(folder/'status.json',rec);a.close()
        if not complete:raise RuntimeError('Matched Static interrupted before1024 updates')
    except BaseException as exc:
        rt.write(folder/'error.json',dict(error_type=type(exc).__name__,message=str(exc),updates=cursor,latest_preserved=latest.exists()))
        raise

def verify():
    p,_=bound();records=[]
    for seed in SEEDS:
        folder=OUT/'training'/f'seed{seed}';cp=folder/'final.pt';r=read(folder/'receipt.json')
        st=torch.load(cp,map_location='cpu',weights_only=False)
        assert r['complete'] and r['checkpoint_sha256']==sha(cp) and st['binding']==binding(seed)
        assert st['updates']==TARGET and st['final']
        assert [e['condition_id'] for e in st['trace']]==p['schedules'][str(seed)]
        assert torch.isfinite(st['basis']).all() and torch.isfinite(st['static']).all()
        for state in st['optimizer']['state'].values():assert float(state['step'])==TARGET
        records.append(dict(seed=seed,path=str(cp),sha256=sha(cp),updates=TARGET))
    rt.write(OUT/'training_acceptance.json',dict(complete=True,records=records,plan_sha256=sha(OUT/'plan.json')))
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','smoke','train','verify']);p.add_argument('--seed',type=int,choices=SEEDS,default=11);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='smoke':smoke()
    elif a.action=='train':train(a.seed)
    else:verify()
if __name__=='__main__':main()
