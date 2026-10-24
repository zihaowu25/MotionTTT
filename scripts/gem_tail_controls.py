"""Sealed, paired GENMO controls for visible-loss attribution and update tails."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np
import torch

import gem_constraints_short as previous
from gem_ttt_diagnosis import save_prediction, score
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import AdaptationFailure, adapt_episode

OUT = ROOT / 'assets/runs/gem_tail_controls_v1'
OLD = previous.OUT
CONFIGS = {
    'fixed_visible': dict(basis='fixed', visible_weight=1.0, inner_lr=0.03, cap=None),
    'meta_lambda03': dict(basis='meta', visible_weight=0.3, inner_lr=0.03, cap=None),
    'meta_lrhalf': dict(basis='meta', visible_weight=1.0, inner_lr=0.015, cap=None),
    'meta_capw': dict(basis='meta', visible_weight=1.0, inner_lr=0.03, cap='train_original_p75'),
}
METRICS = ('pve_h_mm', 'pve_clear_mm', 'pve_all_mm', 'boundary_velocity_mm_s')


def read(path):
    return json.loads(Path(path).read_text())


def plan():
    rt.verify_seal()
    old = read(OLD / 'plan.json')
    event_path = OLD / 'training/coverage_original/events.jsonl'
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    norms = [e['inner'][-1]['weight_norm'] for e in events if e.get('inner')]
    assert len(norms) == 64 and len(old['evaluation_ids']) == 24
    checkpoint = OLD / 'training/coverage_visible/final.pt'
    receipt = read(checkpoint.with_suffix('.complete.json'))
    assert rt.sha(checkpoint) == receipt['sha256'] and receipt['cursor'] == 64
    value = dict(
        version='gem_tail_controls_v1', date='2026-10-24',
        old_plan_sha=rt.sha(OLD / 'plan.json'), old_training_script_sha=old['script_sha'],
        old_seal_sha=old['old_seal_sha'], meta_checkpoint_sha=receipt['sha256'],
        old_train_events_sha=rt.sha(event_path),
        source_sha=rt.sha(Path(__file__)),
        configurations=CONFIGS,
        cap_weight_norm=float(np.quantile(norms, 0.75)),
        cap_rule='75th percentile final online W norm from the 64 old-original training events; no development labels',
        evaluation_ids=old['evaluation_ids'],
        visual_ids=read(OLD / 'visual/selection.json')['ids'],
        reference='same sealed inputs and original v4 Meta-visible checkpoint; 24 observed development conditions',
        fixed_basis='GEM adapter seeded rank-96 basis; W reset to zero each video; no Meta training',
        tail_controls='lambda=0.3; lr=0.015; or per-step L2 cap from train-only norm distribution',
        selection='All four settings and final third inner step fixed before inference; no development tuning',
    )
    path = OUT / 'plan.json'
    if path.exists():
        assert read(path) == value
    else:
        rt.write(path, value)
    print(json.dumps(dict(plan_sha=rt.sha(path), cap=value['cap_weight_norm'], ids=len(value['evaluation_ids']))), flush=True)


def bound_plan():
    p = read(OUT / 'plan.json')
    assert p['source_sha'] == rt.sha(Path(__file__))
    assert p['old_plan_sha'] == rt.sha(OLD / 'plan.json')
    assert p['old_seal_sha'] == rt.sha(rt.OUT / 'protocol/seal.json')
    assert p['meta_checkpoint_sha'] == rt.sha(OLD / 'training/coverage_visible/final.pt')
    return p


def adapt_capped(adapter, episode, cfg, threshold):
    assert episode['contains_labels'] is False and episode['supports']
    weight = adapter.initial_weight()
    trace = []
    for step in range(cfg['inner_steps']):
        loss, details = adapter.support_loss(episode, weight, cfg['loss_mode'])
        gradient = torch.autograd.grad(loss, weight)[0]
        if not torch.isfinite(gradient).all() or not torch.isfinite(loss):
            raise AdaptationFailure('Nonfinite online objective or gradient')
        candidate = weight - cfg['inner_lr'] * gradient
        raw_norm = candidate.norm()
        candidate = candidate * (threshold / raw_norm.clamp_min(1e-12)).clamp(max=1.)
        weight = candidate.detach().requires_grad_(True)
        trace.append(dict(step=step + 1, support_loss=float(loss.detach()),
                          gradient_norm=float(gradient.norm().detach()),
                          raw_weight_norm=float(raw_norm.detach()),
                          weight_norm=float(weight.detach().norm()),
                          cap_applied=bool(raw_norm.detach() > threshold), support=details))
    return weight, trace


def infer(name, rank, workers):
    rt.precision()
    p = bound_plan()
    c = CONFIGS[name]
    adapter = previous.Adapter(rt.config(), c['visible_weight'])
    if c['basis'] == 'meta':
        state = torch.load(OLD / 'training/coverage_visible/final.pt', map_location='cpu', weights_only=False)
        assert state['binding']['plan_sha'] == p['old_plan_sha']
        adapter.basis = state['basis'].cuda()
    cfg = dict(read(rt.OUT / 'protocol/online.json'), inner_lr=c['inner_lr'])
    binding = dict(plan_sha=rt.sha(OUT / 'plan.json'), source_sha=p['source_sha'],
                   checkpoint_sha=p['meta_checkpoint_sha'] if c['basis'] == 'meta' else None,
                   name=name, config=c)
    chosen = [r for r in rt.rows('development') if r['job']['id'] in p['evaluation_ids']]
    assert len(chosen) == len(p['evaluation_ids'])
    with forbid_labels():
        for row in chosen[rank::workers]:
            ident = row['job']['id']
            dest = OUT / 'inference' / name / (ident + '.json')
            if dest.exists():
                old = read(dest)
                assert old['binding'] == binding and old.get('labels_read') is False
                if old['status'] == 'complete':
                    assert rt.sha(OUT / 'predictions' / name / ident / 'body.npz') == old['prediction']['prediction_sha256']
                continue
            episode, input_receipt = rt.load_episode(row)
            common = dict(id=ident, source=row['job']['source_group'], binding=binding, labels_read=False)
            if episode is None:
                rt.write(dest, dict(**common, status='input_failure'))
                continue
            started = time.monotonic()
            failure = None
            trace = []
            try:
                if c['cap'] is None:
                    weight, trace = adapt_episode(adapter, episode, cfg)
                else:
                    weight, trace = adapt_capped(adapter, episode, cfg, p['cap_weight_norm'])
                with torch.no_grad():
                    pred = adapter.reconstruct(episode['final'], weight)
                if not all(torch.isfinite(x).all() for x in pred['parameters'].values()):
                    raise AdaptationFailure('Nonfinite output')
            except AdaptationFailure as exc:
                failure = str(exc)
                with torch.no_grad():
                    pred = adapter.reconstruct(episode['final'], None)
            with np.load(rt.OUT / 'predictions/g0' / ident / 'body.npz') as z:
                canonical = z['root_world'].copy()
                root_delta = float(np.abs(pred['root_world'].cpu().numpy() - canonical).max())
                assert root_delta <= 1e-6
                pred['root_world'] = torch.from_numpy(canonical).to(pred['root_world'].device)
            result = save_prediction(OUT / 'predictions' / name / ident, pred, episode, cfg, input_receipt)
            rt.write(dest, dict(**common, status='complete', fallback=failure, trace=trace,
                                prediction=result, root_roundoff_m=root_delta,
                                seconds=time.monotonic() - started))
            print('infer', name, rank, ident, round(time.monotonic() - started, 1), flush=True)
    adapter.close()
    rt.write(OUT / 'workers' / f'infer_{name}_{rank}.json', dict(complete=True, binding=binding))


def evaluate(name, rank, workers):
    from motionttt.experiments.gem.offline import Geometry, Labels
    from motionttt.experiments.gem.evaluation import body_model
    rt.precision()
    p = bound_plan()
    geometry = Geometry()
    labels = Labels(geometry)
    body = body_model()
    chosen = [r for r in rt.rows('development') if r['job']['id'] in p['evaluation_ids']]
    for row in chosen[rank::workers]:
        ident = row['job']['id']
        dest = OUT / 'evaluation' / name / (ident + '.json')
        if dest.exists():
            continue
        record = read(OUT / 'inference' / name / (ident + '.json'))
        assert record['labels_read'] is False
        if record['status'] != 'complete':
            rt.write(dest, record)
            continue
        episode, _ = rt.load_episode(row)
        label = labels.load(row, episode, full=True)
        path = OUT / 'predictions' / name / ident / 'body.npz'
        assert rt.sha(path) == record['prediction']['prediction_sha256']
        with np.load(path) as z:
            assert np.array_equal(z['frame_ids'], episode['frame_ids'].numpy())
            params = {k: torch.from_numpy(z[k].copy()).cuda() for k in ('betas', 'body_pose', 'global_orient', 'transl')}
            with np.load(rt.OUT / 'predictions/g0' / ident / 'body.npz') as baseline:
                assert np.array_equal(z['root_world'], baseline['root_world'])
        with torch.no_grad():
            vertices = body(**params).vertices
            T = episode['final']['T_camera_from_world'].cuda()
            vertices = torch.einsum('tnc,tcd->tnd', vertices - T[:, None, :3, 3], T[:, :3, :3])
            record['metrics'] = score(dict(vertices_world=vertices), label, geometry, episode, row)
        record['labels_loaded_for_offline_evaluation'] = True
        rt.write(dest, record)
    rt.write(OUT / 'workers' / f'evaluate_{name}_{rank}.json', dict(complete=True, plan_sha=rt.sha(OUT / 'plan.json')))


def summarize():
    p = bound_plan()
    names = ('G0', 'meta_visible') + tuple(CONFIGS)
    records = {}
    for ident in p['evaluation_ids']:
        records[ident] = {}
        for name in names:
            if name == 'G0':
                src = rt.OUT / 'evaluation/g0' / (ident + '.json')
                record = read(src)
                metrics = {k.removeprefix('full_'): v for k, v in record['metrics'].items() if k.startswith('full_')}
            elif name == 'meta_visible':
                src = OLD / 'evaluation/coverage_visible_final' / (ident + '.json')
                record = read(src)
                metrics = record['metrics']
            else:
                src = OUT / 'evaluation' / name / (ident + '.json')
                record = read(src)
                metrics = record.get('metrics', {})
                assert record.get('labels_read') is False
                if record.get('status') == 'complete':
                    pred = OUT / 'predictions' / name / ident / 'body.npz'
                    assert rt.sha(pred) == record['prediction']['prediction_sha256']
            records[ident][name] = dict(source=record['source'], status=record['status'],
                                         fallback=record.get('fallback'), metrics=metrics,
                                         record_sha=rt.sha(src))
            assert record['status'] == ('ready' if name == 'G0' else 'complete')
            assert all(metrics.get(k) is not None and np.isfinite(metrics[k]) for k in METRICS)
    sources = sorted({records[i]['G0']['source'] for i in records})
    assert len(sources) == 11
    rng = np.random.default_rng(20261024)
    results = {}
    for name in names:
        groups = {s: [i for i in p['evaluation_ids'] if records[i]['G0']['source'] == s] for s in sources}
        stats = {}
        for metric in METRICS:
            values = np.array([np.mean([records[i][name]['metrics'][metric] for i in ids]) for ids in groups.values()])
            stats[metric] = dict(mean=float(values.mean()), source_values=values.tolist())
            for reference in ('G0', 'meta_visible'):
                gain = np.array([np.mean([records[i][reference]['metrics'][metric] - records[i][name]['metrics'][metric] for i in ids]) for ids in groups.values()])
                boot = gain[rng.integers(len(gain), size=(10000, len(gain)))].mean(1)
                stats[metric][reference + '_gain'] = float(gain.mean())
                stats[metric][reference + '_gain_ci95'] = np.percentile(boot, [2.5, 97.5]).tolist()
                stats[metric][reference + '_source_wins'] = int((gain > 0).sum())
            per_case = np.array([records[i]['G0']['metrics'][metric] - records[i][name]['metrics'][metric] for i in p['evaluation_ids']])
            stats[metric]['condition_wins'] = int((per_case > 0).sum())
            stats[metric]['degradation_gt5'] = int((per_case < -5).sum())
            stats[metric]['worst_degradation'] = float((-per_case).max())
            stats[metric]['p95_degradation'] = float(np.percentile(-per_case, 95))
        results[name] = dict(metrics=stats, failures=sum(records[i][name]['fallback'] is not None for i in records),
                             conditions=len(records), sources=len(sources))
    rt.write(OUT / 'summary.json', dict(plan_sha=rt.sha(OUT / 'plan.json'),
                                       results=results, paired_records=records,
                                       observed_development=True, one_training_seed=True,
                                       no_checkpoint_selection=True))
    print(json.dumps({n: {k: round(v['mean'], 3) for k, v in results[n]['metrics'].items()} for n in names}, indent=2))


def smoke():
    rt.precision()
    p = bound_plan()
    row = next(r for r in rt.rows('development') if r['job']['id'] == p['evaluation_ids'][0])
    episode, _ = rt.load_episode(row)
    adapter = previous.Adapter(rt.config(), 1.)
    zero = adapter.initial_weight().detach()
    with forbid_labels(), torch.no_grad():
        a = adapter.reconstruct(episode['final'], None)
        b = adapter.reconstruct(episode['final'], zero)
    assert all(torch.equal(a['parameters'][k], b['parameters'][k]) for k in a['parameters'])
    assert torch.equal(a['root_world'], b['root_world'])
    adapter.close()
    rt.write(OUT / 'smoke.json', dict(zero_step_equal=True, labels_read=False,
                                    input_id=row['job']['id'], plan_sha=rt.sha(OUT / 'plan.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('plan', 'smoke', 'infer', 'evaluate', 'summarize'))
    parser.add_argument('--name', choices=CONFIGS, default='fixed_visible')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.action == 'plan':
        plan()
    elif args.action == 'smoke':
        smoke()
    elif args.action == 'summarize':
        summarize()
    else:
        globals()[args.action](args.name, args.rank, args.workers)
