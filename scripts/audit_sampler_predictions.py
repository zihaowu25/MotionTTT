"""Recompute saved diagnostic metrics in float64, without model inference."""
from pathlib import Path
import sys, json, argparse, hashlib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import run_transfer_recovery
import run_transfer_coverage as c
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels, load_observation_bundle


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(kind, budget):
    if kind == 'meta':
        import train_sampler_adaptation as module
        module.config()
        out = module.OUT
        folder_name = f'evaluation_{budget}'
        assert json.loads((out / f'evaluate{budget}_exit_codes.json').read_text()) == [0] * 8
    else:
        import diagnose_observation_geometry as module
        module.gate()
        out = module.OUT
        folder_name = 'evaluation'
        assert json.loads((out / 'evaluate_exit_codes.json').read_text()) == [0] * 5
    rows = [r for r in c.rows() if r['job']['split'] == 'validation']
    assert len(rows) == 58
    fingerprints, gaps, total = {}, [], 0
    for row in rows:
        folder = out / folder_name / row['job']['id']
        result_path = folder / 'results.json'
        rec = json.loads(result_path.read_text())
        ref_path = ROOT / 'assets/diagnostics/sampler_transfer_v5/evaluation' / folder.name / 'reference.npz'
        with np.load(ref_path) as ref:
            gt = ref['gt_centered_mesh'].astype(np.float64)
            base = ref['centered_mesh']
            root = ref['root_world']
            erased, visible = ref['erased_mask'], ref['visible_mask']
        assert sha(row['path']) == row['sha256']
        ep, _ = load_episode_bank(row['path'], expected_metadata=row['metadata'])
        assert ep.labels is None
        record_row = row['job']['row']
        assert sha(record_row['labels']) == record_row['labels_sha256']
        obs = load_observation_bundle(record_row['observations'])
        labels = load_motion_labels(record_row['labels'], obs.frame_ids)
        valid = (labels.label_valid & ep.targets.frame_valid[:, None]).numpy()
        assert np.array_equal(visible, (ep.O.numpy() & valid))
        masks = {'erased_pve_mm': erased, 'visible_pve_mm': visible, 'all_pve_mm': valid}
        if kind == 'meta':
            with np.load(folder / 'reference.npz') as own:
                assert np.array_equal(own['centered_mesh'], base)
                assert np.array_equal(own['root_world'], root)
                assert np.array_equal(own['gt_centered_mesh'], gt.astype(np.float32))
            assert rec['labels_used_for_updates'] is False
            variants = rec['variants']
            assert len(variants) == 3
        else:
            assert rec['labels_used_for_deployable_updates'] is False
            assert len(rec['deployable']) == 8
            assert all(not r['GT_root_used'] for r in rec['deployable'].values())
            assert rec['offline_diagnostic_GT_root']['GT_root_used']
            variants = dict(rec['deployable'], GT_root_DIAGNOSTIC=rec['offline_diagnostic_GT_root'])
        for name, record in variants.items():
            path = folder / (name + '.npz')
            with np.load(path) as prediction:
                mesh = prediction['centered_mesh']
                assert mesh.shape == gt.shape and np.isfinite(mesh).all()
                assert np.array_equal(prediction['root_world'], root)
            assert len(record['trace']) == 3
            assert all(np.isfinite(t['loss']) and np.isfinite(t['gradient_norm']) for t in record['trace'])
            error = np.sqrt(((mesh.astype(np.float64) - gt) ** 2).sum(-1)) * 1000
            for key, mask in masks.items():
                gap = abs(float(error[mask].mean()) - record['metrics'][key])
                assert gap < .001, (folder.name, name, key, gap)
                gaps.append(gap)
            fingerprints[str(path.relative_to(ROOT))] = sha(path)
            total += 1
        fingerprints[str(result_path.relative_to(ROOT))] = sha(result_path)
    assert total == (174 if kind == 'meta' else 522)
    record = dict(complete=True, conditions=58, predictions=total,
                  max_metric_gap_mm=max(gaps), finite=True, root_bitwise_frozen=True,
                  recomputed_metrics=list(masks), baseline_exactly_paired_with_v5=True,
                  labels_used_only_for_offline_audit=True, formal_test_accessed=False,
                  source_sha256=sha(__file__), file_sha256=fingerprints)
    dest = out / (f'completed_integrity_audit_{budget}.json' if kind == 'meta' else 'completed_integrity_audit.json')
    dest.write_text(json.dumps(record, indent=2))
    print({k: v for k, v in record.items() if k != 'file_sha256'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=['meta', 'geometry'])
    p.add_argument('--budget', type=int, choices=[64, 256], default=256)
    args = p.parse_args()
    main(args.kind, args.budget)
