"""Immutable protocol bindings and configuration; no body-label loading."""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import torch

from motionttt.runtime import sha256_file

ROOT = Path(__file__).resolve().parents[2]
_run_id = os.environ.get('MOTIONTTT_POSE_RUN', '')
if _run_id and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', _run_id):
    raise ValueError('Run ID must be a single safe directory name')
OUT = ROOT / 'assets/runs/occluded_pose_ttt_v3'
if _run_id:
    OUT = OUT / _run_id
OLD = ROOT / 'assets/runs/paper_ttt_v2'


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_files():
    files = list((ROOT / 'motionttt/pose_recovery').glob('*.py'))
    files += list((ROOT / 'motionttt/ttt').glob('*.py'))
    files += [ROOT / p for p in ('scripts/occluded_pose_ttt.py', 'scripts/run_pose_formal_experiments.py', 'scripts/prepare_paper_ttt.py',
              'motionttt/backbones/diffusion_adapter.py', 'motionttt/observations/raster_occlusion.py',
              'motionttt/backbones/body_export.py', 'motionttt/backbones/external_mesh_provider.py',
              'motionttt/backbones/external_rgb_extractor.py', 'motionttt/workflow.py',
              'motionttt/data/episode_bank.py', 'motionttt/observations/reliability.py')]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(files)}


def gate():
    plan = json.loads((OUT / 'plan.json').read_text())
    if plan['source_files'] != source_files():
        raise ValueError('Source binding changed: create an explicit new run/version')
    design = OUT / 'protocol/design_bound.txt' if plan.get('protocol_snapshots') else ROOT / 'skills/060_20261007_occluded_pose_ttt_paper_design.md'
    bindings = [('frontend_sha256', OUT / 'frontend.json'), ('design_sha256', design)]
    if plan.get('experiment_sha256'):
        bindings.append(('experiment_sha256', OUT / 'protocol/experiment_bound.txt'))
    for key, path in bindings:
        if sha256_file(path) != plan[key]:
            raise ValueError(f'Protocol binding changed: {key}')
    return plan


def config(name, seed=11, presentations=1024):
    if presentations < 1 or seed not in (11, 29, 47):
        raise ValueError('Positive presentation budget and registered seed required')
    choices = {'similarity_historical': ('similarity', 'historical'),
               'translation_historical': ('translation', 'historical'),
               'full2d_historical': ('full2d', 'historical'),
               'similarity_varied': ('similarity', 'varied'),
               'translation_varied': ('translation', 'varied'),
               'full2d_varied': ('full2d', 'varied'),
               'static_varied': ('similarity', 'varied'),
               'static_historical': ('similarity', 'historical')}
    mode, policy = choices[name]
    return dict(name=name, seed=seed, presentations=presentations, budget_unit='effective_optimizer_updates', max_attempts=20*presentations, loss_mode=mode,
                episode_policy=policy, training_mode='static' if name.startswith('static') else 'meta',
                rank=96, basis_seed=20261005, inner_steps=3, inner_lr=.006968142606265848,
                inner_clip=None, outer_lr=3e-4, outer_clip=1., chunk_size=2,
                guidance_norm_curvature_floor_m_s2=1e-6, guidance_norm_forward_and_first_gradient='exact native', sampling_steps=50, fp32=True, tf32=False, final_step_only=True,
                fast_initialization='zero per video', full_second_order=not name.startswith('static'))


def strict_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def backbone_binding():
    from motionttt.paths import ProjectPaths
    from motionttt.workflow import resolve_path
    paths = ProjectPaths.load(); cfg = json.loads((OUT / 'frontend.json').read_text())
    settings = cfg['provider']
    upstream = resolve_path(settings.get('upstream_root', '{project_root}/../open-source/DuoMo'), paths).resolve()
    checkpoints = resolve_path(settings.get('checkpoint_root', '{assets_root}/checkpoints/external/reconstruction'), paths).resolve()
    resources = {f'{stage}/{name}':dict(path=str(checkpoints / stage / name), sha256=sha256_file(checkpoints / stage / name))
                 for stage in ('duomo_cam','duomo_world') for name in ('checkpoint.pt','config.yaml')}
    return dict(resources=resources, upstream_commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip())


def adapter():
    from motionttt.paths import ProjectPaths
    from motionttt.workflow import provider_from_config
    from motionttt.backbones.diffusion_adapter import DiffusionAdapter
    torch.set_num_threads(2)
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    cfg = json.loads((OUT / 'frontend.json').read_text())
    result = DiffusionAdapter(provider_from_config(cfg, ProjectPaths.load(), torch.device('cuda')), rank=96, seed=20261005)
    strict_precision()  # Upstream imports set TF32; enforce after loading them.
    expected = gate()['backbone']
    actual = result.provider.fingerprint()
    if expected['resources'] != actual['resources'] or expected['upstream_commit'] != actual['upstream_commit']:
        raise ValueError('Pretrained checkpoint/upstream version changed')
    if result.provider.steps != 50:
        raise ValueError('Protocol requires complete 50-step sampling')
    return result


def rows(policy=None, train=None):
    plan = gate()
    result = json.loads((OUT / 'episode_index.json').read_text())
    if {r['job']['id'] for r in result} != {j['id'] for j in plan['jobs']}:
        raise ValueError('Preparation incomplete; retain all planned conditions')
    return [r for r in result if (policy is None or r['job']['policy'] == policy)
            and (train is None or (r['job']['split'] == 'train') == train)]
