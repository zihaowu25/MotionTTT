"""Actual RGB erasure and fresh evidence, with separate offline label manifest."""
import dataclasses
import fcntl
import json
import time
from pathlib import Path
import numpy as np
import torch
from .runtime import ROOT, OUT, OLD, write, digest, source_files, gate, adapter, strict_precision, backbone_binding
from motionttt.runtime import sha256_file
from motionttt.observations.raster_occlusion import limb_raster, points_in_raster, save_mask, extract_raster, mask_digest
from motionttt.data.episodes import InsufficientObservations


def plan(debug=False):
    if (OUT / 'plan.json').exists():
        raise FileExistsError('Immutable preparation plan already exists')
    old = json.loads((OLD / 'episode_index.json').read_text())
    ready = [r for r in old if r['status'] == 'ready']
    if debug:
        selected = []
        for training, count in [(True, 2), (False, 1)]:
            pool = [r for r in ready if (r['job']['split'] == 'train') == training]
            candidates = sorted({r['job']['row']['candidate_id'] for r in pool}, key=digest)
            selected += [r for r in pool if r['job']['row']['candidate_id'] in candidates[:count]]
    else:
        selected = old  # Keep failed observations in every denominator.
    jobs = []
    for ordinal, row in enumerate(sorted(selected, key=lambda r: digest(r['job']['id']))):
        for policy in ('historical', 'varied'):
            j = dict(row['job'], policy=policy, id=row['job']['id']+'_'+policy, support_draw_seed=[11,29,47][ordinal % 3])
            rng = np.random.default_rng(int(digest(j['id'])[:16], 16))
            j['deployment_geometry'] = 'capsule' if policy == 'historical' else str(rng.choice(['capsule', 'screen']))
            j['duration'] = 1. if policy == 'historical' else float(rng.choice([.5, 1., 2.]))
            j['support_geometry'] = ['capsule', 'capsule'] if policy == 'historical' else [str(rng.choice(['capsule', 'screen'])) for _ in range(2)]
            j['support_seconds'] = None if policy == 'historical' else [float(rng.choice([.5, 1., 2.])) for _ in range(2)]
            if debug and policy == 'varied' and ordinal % 2:
                # Stratified branch coverage in smoke mode, not a formal draw.
                j['deployment_geometry'] = 'screen'
                j['id'] += '_screen'
            jobs.append(j)
    write(OUT / 'frontend.json', json.loads((OLD / 'frontend_provider_config.json').read_text()))
    labels = json.loads((OLD / 'offline_labels.json').read_text())
    ids = {j['row']['candidate_id'] for j in jobs}
    write(OUT / 'offline_labels.json', {k: v for k, v in labels.items() if k in ids})
    (OUT / 'protocol').mkdir(parents=True, exist_ok=True)
    for source, target in [('skills/060_20261007_occluded_pose_ttt_paper_design.md','design_bound.txt'),('skills/experiment.md','experiment_bound.txt')]:
        (OUT / 'protocol' / target).write_bytes((ROOT / source).read_bytes())
    write(OUT / 'plan.json', dict(version='occluded_pose_ttt_formal_v1', debug_only=debug, jobs=jobs,
          source_files=source_files(), frontend_sha256=sha256_file(OUT / 'frontend.json'),
          design_sha256=sha256_file(OUT / 'protocol/design_bound.txt'),
          experiment_sha256=sha256_file(OUT / 'protocol/experiment_bound.txt'), protocol_snapshots=True,
          support_seed_rule='11/29/47 balanced by SHA-sorted original conditions; same assignment across policies',
          old_index_sha256=sha256_file(OLD / 'episode_index.json'), labels_read_by_preparation=False,
          geometry_draws='deployment and supports independently seeded', duration_distribution=[.5, 1., 2.],
          seeds=[11, 29, 47], sampling_steps=50, tf32=False, backbone=backbone_binding(), no_new_unseen_test_claim=True))
    print('planned', len(jobs), 'debug' if debug else 'formal', flush=True)


def raster(obs, available, parts, pid, seconds, seed, geometry):
    mask, target, info = limb_raster(obs, available, parts, [pid], seconds, seed)
    if geometry == 'screen':
        # Fixed screen rectangle for the same reliable-observation interval.
        frames = np.flatnonzero(mask.any((1, 2)))
        ys, xs = np.where(mask[frames].any(0))
        mask = np.zeros_like(mask)
        mask[frames, ys.min():ys.max()+1, xs.min():xs.max()+1] = True
        target = available & points_in_raster(obs.uv, mask)
        info['bbox_xyxy'] = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]
    elif geometry != 'capsule':
        raise ValueError('Unknown geometry')
    if target.sum() < 32:
        raise InsufficientObservations('Too few reliable erased targets')
    info.update(geometry=geometry, target_count=int(target.sum()),
                target_part_count=int((target & (parts == pid)[None]).sum()),
                mask_sha256=mask_digest(mask))
    return mask, target, info


def worker(rank=0, workers=8):
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    from prepare_paper_ttt import task, tree
    from motionttt.paths import ProjectPaths
    from motionttt.workflow import extractor_from_config, cache_from_config, configs_for_episode
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.data.episode_bank import save_episode_bank
    from motionttt.contracts import RecoveryTask, RecoveryTargets, Episode
    from motionttt.observations.reliability import reliable_mask, ReliabilityConfig
    p = gate(); a = adapter(); paths = ProjectPaths.load()
    cfg = json.loads((OUT / 'frontend.json').read_text())
    extractor = extractor_from_config(cfg, paths); proposals = cache_from_config(paths)
    parts = torch.tensor(json.loads((ROOT / 'assets/topology/declared_body_parts.json').read_text())['vertex_to_part'], device='cuda')
    for job in p['jobs'][rank::workers]:
        folder = OUT / 'inputs' / job['id']; folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / 'receipt.json'
        with (folder / 'lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.exists():
                previous = json.loads(receipt.read_text())
                if previous['plan_sha256'] not in [sha256_file(OUT / 'plan.json'), *p.get('compatible_preparation_plans', [])]:
                    raise ValueError('Existing input belongs to another plan')
                for key in ('bank', 'cache'):
                    if key in previous and sha256_file(previous[key]) != previous[key+'_sha256']:
                        raise ValueError('Corrupted prepared input')
                continue
            start = time.perf_counter(); row = job['row']; seed = job['seed']
            if sha256_file(row['observations']) != row['observations_sha256']:
                raise ValueError('Observation binding changed')
            obs = load_observation_bundle(row['observations']).to('cuda')
            settings = configs_for_episode(cfg, paths, obs)
            requested = obs.frame_valid[:, None].expand_as(obs.confidence).clone()
            common = dict(job=job, labels_read=False, plan_sha256=sha256_file(OUT / 'plan.json'))
            try:
                D, _, d_info = raster(obs, requested, parts, job['part_id'], job['duration'], seed+1, job['deployment_geometry'])
                save_mask(folder / 'deployment.npz', D)
                strict_precision()
                deployed = extract_raster(extractor, obs, requested, D, seed=seed+10, margin=settings.pixel_margin)
                O = reliable_mask(deployed, ReliabilityConfig(settings.min_confidence, settings.max_speed_pixels_per_second, settings.allow_diagnostic_visibility))
                deployed = dataclasses.replace(deployed, reliable_visible=O, rgb_paths=obs.rgb_paths)
                final = task(deployed, a.provider, extractor, proposals, O, D, seed+3000, settings)
                from motionttt.ttt.support import missing_limb_and_duration
                pid, historic_duration, selection = missing_limb_and_duration(deployed, O, parts)
                durations = historic_duration if job['support_seconds'] is None else job['support_seconds']
                supports = []; details = []; fallback = None
                try:
                    for i, seconds in enumerate(durations):
                        S, M, info = raster(deployed, O, parts, pid, seconds, seed+job['support_draw_seed']+100+i*997, job['support_geometry'][i])
                        fresh = task(deployed, a.provider, extractor, proposals, O & ~M, D | S, seed+1000+i, settings)
                        supports.append(RecoveryTask(fresh, M)); save_mask(folder / f'support_{i}.npz', S)
                        details.append(dict(info, path=str(folder / f'support_{i}.npz'),
                                            sha256=sha256_file(folder / f'support_{i}.npz')))
                except InsufficientObservations as exc:
                    supports = []; fallback = str(exc)
                ep = Episode(supports, final, final, RecoveryTargets.from_observations(deployed), ~O, O, torch.zeros_like(O), None).validate()
                metadata = dict(common, selection=selection, deployment=d_info, supports=details,
                                fallback_reason=fallback, contains_labels=False,
                                deployment_mask_sha256=sha256_file(folder / 'deployment.npz'))
                save_episode_bank(folder / 'episode.pt', ep, metadata)
                caches = {}
                for name, t, sd in [('final', final, seed+3000)] + [(f'support_{i}', s.task, seed+1000+i) for i, s in enumerate(supports)]:
                    strict_precision(); caches[name] = a.prepare(t, sd)
                    error = float((caches[name]['baseline_mesh']-t.proposal.mesh_world()).abs().max())
                    if error >= 1e-5:
                        raise RuntimeError(f'Same-input proposal/cache disagreement {error}')
                torch.save(dict(contains_labels=False, bank_sha256=sha256_file(folder / 'episode.pt'), caches=tree(caches, 'cpu')), folder / 'cache.pt')
                write(receipt, dict(common, status='fallback' if fallback else 'ready', metadata=metadata,
                      bank=str(folder / 'episode.pt'), bank_sha256=sha256_file(folder / 'episode.pt'),
                      cache=str(folder / 'cache.pt'), cache_sha256=sha256_file(folder / 'cache.pt'), seconds=time.perf_counter()-start))
            except (InsufficientObservations, ValueError) as exc:
                if isinstance(exc, ValueError) and str(exc) not in ('No permitted real RGB frame is available for extraction', 'No permitted person was detected; dense correspondences cannot be fabricated'):
                    raise
                write(receipt, dict(common, status='input_failure', reason=str(exc), seconds=time.perf_counter()-start))
            print('prepared', job['id'], json.loads(receipt.read_text())['status'], flush=True)
    a.close()


def index():
    p = gate()
    result = [json.loads((OUT / 'inputs' / j['id'] / 'receipt.json').read_text()) for j in p['jobs'] if (OUT / 'inputs' / j['id'] / 'receipt.json').exists()]
    write(OUT / 'episode_index.json', result)
    write(OUT / 'preparation_status.json', dict(requested=len(p['jobs']), completed=len(result),
          statuses={k: sum(r['status'] == k for r in result) for k in ('ready', 'fallback', 'input_failure')}))
    print('indexed', len(result), '/', len(p['jobs']), flush=True)
