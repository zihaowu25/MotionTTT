"""Shared state and provenance for finite, label-free TTT horizon workers."""
from pathlib import Path
import contextlib,copy,hashlib,json,os,platform,random,shutil,subprocess,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
SCHEMA='ttt_horizon_v1'
def clean(x):
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,torch.Tensor):return clean(x.detach().cpu().tolist())
    return x
def digest(x):return hashlib.sha256(json.dumps(clean(x),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.partial')
    with q.open('w') as f:json.dump(clean(value),f,sort_keys=True,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    q.replace(p)
def actual_updates(trace):
    return sum(bool(t.get('successful_update',t.get('optimizer_updated',not t.get('failure') and (t.get('loss') is not None or t.get('support_loss') is not None)))) for t in trace)
def make_binding(backbone,case,config,checkpoint,inputs,source_files):
    files=dict(source_files) if isinstance(source_files,dict) else {str(p):sha(p) for p in source_files}
    files['scripts/ttt_horizon_common.py']=sha(__file__)
    for n in ['target_k','final_step','inner_steps','max_updates']:
        config=copy.deepcopy(config);config.pop(n,None)
    commit=subprocess.check_output(['git','-c','safe.directory='+str(ROOT),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result=dict(schema=SCHEMA,backbone=backbone,case=case,online=config,checkpoint=checkpoint,inputs=inputs,source_files=files,source_commit=commit,
                seed=11,save_every=10,max_k=1000,trajectory='continuous W0; fixed supports; no per-K optimization restarts',
                online_labels_allowed=False,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)
    return clean(result)
def seed_everything(seed=11):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch_cpu'])
    if r['torch_cuda']:torch.cuda.set_rng_state_all(r['torch_cuda'])
def _validate_prediction(p,binding,k=None):
    r=read(p);assert r.get('complete'),('Incomplete prediction',p)
    assert r.get('binding_sha256')==digest(binding),('Prediction binding changed',p)
    npz=p.with_suffix('.npz');assert sha(npz)==r['prediction_sha256'],('Prediction SHA mismatch',p)
    if k is not None:assert r['step']==k
    assert not r.get('labels_read_online',False)
    return r
def initialize_or_restore(output,binding,initial_weight,device):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);bp=output/'binding.json'
    if bp.exists():assert read(bp)==clean(binding),'Horizon resume binding differs'
    else:write(bp,binding)
    pointer=output/'latest.json'
    if not pointer.exists():
        assert not list(output.glob('k*.json')),'Predictions exist without recovery state'
        return initial_weight.detach().to(device).requires_grad_(True),0,[],None
    r=read(pointer);assert r['binding_sha256']==digest(binding)
    path=output/r['path'];assert path.is_relative_to(output) and sha(path)==r['sha256']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['binding']==clean(binding) and state['step']==r['step']
    w=state['weight'];assert tuple(w.shape)==tuple(initial_weight.shape) and w.dtype==initial_weight.dtype and torch.isfinite(w).all()
    trace=state['trace'];steps=[x['step'] for x in trace];assert steps==sorted(set(steps))
    if trace:assert steps[-1]<=state['step']
    if not state['failure'] and state['step']>0:assert trace and steps[-1]==state['step'] and actual_updates(trace)==state['step']
    for p in output.glob('k*.json'):
        if p.stem[1:].isdigit():_validate_prediction(p,binding,int(p.stem[1:]))
    restore_rng(state['rng'])
    return w.to(device).detach().requires_grad_(True),state['step'],trace,state['failure']
def save_progress(output,binding,W,step,trace,failure=None,checkpoint=False):
    output=Path(output);assert 0<=step<=1000
    assert torch.isfinite(W).all(),'Recovery weight must be last finite value'
    state=dict(schema=SCHEMA,binding=clean(binding),step=step,actual_updates=actual_updates(trace),weight=W.detach().cpu(),trace=trace,failure=failure,rng=rng_state())
    folder=output/('fast_weights' if checkpoint else 'recovery');folder.mkdir(parents=True,exist_ok=True)
    path=folder/(f'W_step{step:04d}.pt' if checkpoint else f'step{step:04d}.pt')
    pointer=output/'latest.json';old=read(pointer) if pointer.exists() else None
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.partial');torch.save(state,tmp)
    if path.exists() and checkpoint:
        original=torch.load(path,map_location='cpu',weights_only=False)
        assert original['binding']==state['binding'] and original['step']==step and original['trace']==trace and torch.equal(original['weight'],state['weight']),('Immutable checkpoint differs',path)
        tmp.unlink()
    else:tmp.replace(path)
    write(pointer,dict(complete=True,path=str(path.relative_to(output)),sha256=sha(path),step=step,actual_updates=state['actual_updates'],binding_sha256=digest(binding)))
    write(output/'trace.json',dict(rows=trace,actual_updates=state['actual_updates'],cursor=step,failure=failure))
    if old:
        prev=output/old['path']
        if prev!=path and prev.parent==output/'recovery' and prev.exists():prev.unlink()
def prediction_record(output,binding,k,root_exact,status='ready',failure=None,actual_updates=None,seconds=None):
    output=Path(output);path=output/f'k{k:02d}.npz';p=path.with_suffix('.json');h=sha(path)
    expected=dict(complete=True,step=k,status=status,failure=failure,fallback_reason=failure,actual_updates=k if actual_updates is None else actual_updates,
                  prediction_sha256=h,binding_sha256=digest(binding),labels_read_online=False,root_exact=bool(root_exact))
    old=read(p) if p.exists() else {}
    if old.get('horizon_record'):
        for key in ['step','status','actual_updates','prediction_sha256','binding_sha256','root_exact']:
            assert old[key]==expected[key],('Immutable prediction record differs',p,key)
        return old
    if old.get('binding_sha256'):assert old['binding_sha256']==expected['binding_sha256']
    if old.get('prediction_sha256'):assert old['prediction_sha256']==h
    with np.load(path,allow_pickle=False) as z:
        assert np.isfinite(z['vertices_world']).all() and np.isfinite(z['root_world']).all()
        expected.update(frames=len(z['frame_ids']),vertices=int(z['vertices_world'].shape[1]))
    old.update(expected);old.update(horizon_record=True,seconds=seconds if seconds is not None else old.get('seconds'))
    write(p,old);return old
def copy_baseline_prediction(output,binding,k,failure,actual_updates):
    output=Path(output);base=output/'k00.npz';dest=output/f'k{k:02d}.npz';_validate_prediction(base.with_suffix('.json'),binding,0)
    if not dest.exists():
        tmp=dest.with_name(dest.name+'.partial');shutil.copyfile(base,tmp);tmp.replace(dest)
    assert sha(dest)==sha(base)
    return prediction_record(output,binding,k,True,status='fallback',failure=failure,actual_updates=actual_updates,seconds=0.)
def finish_online(output,binding,target_k,step,trace,failure=None,extra=None):
    output=Path(output);predictions={}
    for k in range(0,target_k+1,10):predictions[str(k)]=_validate_prediction(output/f'k{k:02d}.json',binding,k)
    write(output/'online_receipt.json',dict(complete=True,target_k=target_k,step=step,actual_updates=actual_updates(trace),failure=failure,
          status='failed_with_fallback' if failure else 'ready',binding_sha256=digest(binding),predictions=predictions,
          labels_read_online=False,root_exact=all(x['root_exact'] for x in predictions.values()),trace_rows=len(trace),extra=extra,ended=time.time()))

