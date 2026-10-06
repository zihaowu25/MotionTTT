"""Immutable experiment contracts; prediction-side code never reads body labels."""
from pathlib import Path
import json,hashlib,os,torch
from motionttt.runtime import sha256_file
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from .adapter import MotionFastWeights
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'assets/runs/paper_ttt_v2'
OUT=ROOT/'assets/runs/ttt_expansion_v1'
BASE_LR=.006968142606265848
SUPPORT_SEEDS=[11,29,47]
BASIS_SEEDS=[20261005,20261006,20261007]

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.partial');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(path)
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def order(value):return hashlib.sha256(str(value).encode()).hexdigest()
def load_plan():
    plan=json.loads((OUT/'plan.json').read_text())
    for file,sha in plan['source_files'].items():
        if sha256_file(ROOT/file)!=sha:raise RuntimeError('Experiment source binding changed: '+file)
    if sha256_file(OLD/'episode_index.json')!=plan['old_index_sha256']:raise RuntimeError('Old bank index changed')
    return plan

_PROVIDER=None

def adapter(kind='original',seed=20261005):
    global _PROVIDER
    torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((OLD/'frontend_provider_config.json').read_text())
    if _PROVIDER is None:_PROVIDER=provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda'))
    # Upstream module import sets matmul precision high. Lock AFTER loading.
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return MotionFastWeights(_PROVIDER,kind,seed)

def retained(row):return row['status']=='input_failure'
def selected(plan,split):return plan['train_diagnostic'] if split=='train' else plan['development']
def original_inputs(row,device='cuda'):
    from motionttt.ttt.inputs import load_inputs
    return load_inputs(row,device)
def policy_key(part,duration,phase):return f'{part}_{duration}_{phase}'
def support_dir(row,key,seed,track='oracle_control'):
    return OUT/'support_banks'/row['job']['id']/track/key/f'seed_{seed}'
def support_inputs(row,key,seed,track='oracle_control',device='cuda'):
    from motionttt.data.episode_bank import load_episode_bank
    directory=support_dir(row,key,seed,track);receipt=json.loads((directory/'receipt.json').read_text())
    if receipt['status']!='ready':return None,None,receipt
    for name in ('bank','cache'):
        if sha256_file(receipt[name])!=receipt[name+'_sha256']:raise RuntimeError('Support asset changed')
    ep,_=load_episode_bank(receipt['bank'],device)
    cc=torch.load(receipt['cache'],map_location=device,weights_only=True)
    assert ep.labels is None and cc['contains_labels'] is False
    return ep,cc['caches'],receipt

def result_path(row,variant):return OUT/'predictions'/row['job']['id']/variant

def seal_prediction(row,variant,prediction,targets,meta):
    from motionttt.ttt.inputs import save_prediction
    dest=result_path(row,variant);dest.mkdir(parents=True,exist_ok=True)
    cfgsha=digest(meta['configuration'])
    path=dest/'motion.npz';save_prediction(path,prediction,targets,{'labels_read':False,'configuration_sha256':cfgsha,'input_sha256':row.get('bank_sha256'),'version':'ttt_expansion_v1'})
    write(dest/'receipt.json',dict(meta,complete=True,labels_read=False,configuration_sha256=cfgsha,prediction_sha256=sha256_file(path),plan_sha256=sha256_file(OUT/'plan.json'),condition_id=row['job']['id'],source_group=row['job']['source_group'],variant=variant))

def completed(row,variant,config):
    p=result_path(row,variant)/'receipt.json'
    if not p.exists():return False
    r=json.loads(p.read_text());assert r['complete'] and r['configuration_sha256']==digest(config) and r['plan_sha256']==sha256_file(OUT/'plan.json')
    if r.get('prediction_sha256'):assert sha256_file(p.parent/'motion.npz')==r['prediction_sha256']
    return True
