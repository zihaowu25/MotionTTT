"""Run provenance and paths, independent of historical DuoMo source bindings."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
from functools import lru_cache
import torch
from motionttt.paths import ProjectPaths

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'assets/runs/gem_ttt_v1'
DATA = ProjectPaths.load().dataset_root
if DATA != Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT'):
    raise ValueError('GEM datasets must use the canonical MotionTTT dataset root')
OLD = ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2'


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(tmp,path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def precision():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(4)


def config():
    return json.loads((ROOT/'configs/backbones/gem.json').read_text())


def source_binding():
    paths=[ROOT/'motionttt/backbones/gem'/p for p in ['__init__.py','adapter.py','conditioning.py']]
    paths += [ROOT/'motionttt/experiments/gem'/p for p in ['__init__.py','runtime.py','preparation.py',
        'offline.py','calibration.py','training.py','inference.py','evaluation.py','visual.py',
        'execution.py','debug.py','meta_debug.py','distributed_debug.py','postprocessing.py','meta_math_debug.py',
        'training_precision.py','precision_debug.py']]
    paths += [ROOT/p for p in ['motionttt/backbones/base.py','motionttt/ttt/episodic.py',
             'motionttt/ttt/fast_weights.py','motionttt/ttt/objectives.py','scripts/gem_ttt.py',
             'scripts/gem_distributed_entry.py','configs/backbones/gem.json']]
    paths += [ROOT/p for p in ['scripts/run_gem_closed_loop.py','scripts/gem_worker_receipt.py',
                              'scripts/verify_gem_external_long_identity.py']]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths if p.exists() and not p.name.startswith('.')}


def verify_seal():
    binding = json.loads((OUT/'protocol/seal.json').read_text())
    if (binding['source_files'] != source_binding() or binding['plan_sha256'] != sha(OUT/'plan.json') or
        binding['online_sha256'] != sha(OUT/'protocol/online.json') or
        binding['inputs_manifest_sha256'] != sha(OUT/'protocol/inputs.json') or
        binding['assets_manifest_sha256'] != sha(OUT/'protocol/assets.json') or
        binding['training_precision_sha256'] != sha(OUT/'protocol/training_precision.json')):
        raise ValueError('Source/plan differs from sealed run; make an explicit version migration')
    return binding


def rows(split=None):
    plan=json.loads((OUT/'plan.json').read_text())
    return [x for x in plan['jobs'] if split is None or (x['job']['split']=='train')==(split=='train')]


def load_episode(record, device='cpu'):
    receipt_path=OUT/'inputs'/record['job']['id']/'receipt.json'
    if (OUT/'protocol/seal.json').exists():
        if sha(receipt_path)!=sealed_inputs()[record['job']['id']]['receipt_sha256']:
            raise ValueError('Input receipt differs from the sealed dataset')
    receipt=json.loads(receipt_path.read_text())
    if receipt['status']=='input_failure':
        return None, receipt
    p=Path(receipt['episode'])
    if sha(p)!=receipt['episode_sha256']:
        raise ValueError('Episode checksum changed')
    episode=torch.load(p,map_location=device,weights_only=True)
    if episode.get('contains_labels') is not False:
        raise ValueError('Online episode contains labels')
    from motionttt.ttt.episodic import restrict_recovery_observations
    return restrict_recovery_observations(episode), receipt


@lru_cache(maxsize=1)
def sealed_inputs():
    return json.loads((OUT/'protocol/inputs.json').read_text())
