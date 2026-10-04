"""Integrate paired validation diagnostics; no method selection or test access."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import diagnose_recovery_updates as d
OUT = d.OUT
MODES = ['part_duration_matched', 'part_matched_duration_mismatch',
         'part_mismatch_duration_matched', 'both_mismatched']
EFFECTS = {'part_match_at_matched_duration': (MODES[0], MODES[2]),
           'duration_match_at_matched_part': (MODES[0], MODES[1]),
           'both_match_vs_both_mismatch': (MODES[0], MODES[3])}


def stats(values):
    groups = {}
    for source, clip, value in values:
        groups.setdefault(source, {}).setdefault(clip, []).append(value)
    a = np.array([np.mean([np.mean(x) for x in c.values()]) for _, c in sorted(groups.items())])
    if not len(a):
        raise ValueError('No paired observations')
    rng = np.random.default_rng(20261004)
    bs = a[rng.integers(0, len(a), (10000, len(a)))].mean(1)
    return {'conditions': len(values), 'sources': len(a), 'mean_equal_source': float(a.mean()),
            'source_bootstrap_95_ci': np.quantile(bs, [.025, .975]).tolist(),
            'positive_conditions': sum(v[2] > 0 for v in values)}


def main():
    phase1 = {r['task_id']: r for r in
              [json.loads(p.read_text()) for p in (OUT / 'cases').glob('*/diagnostics.json')]}
    caps = [json.loads(p.read_text()) for p in (OUT / 'capacity').glob('*_H1.json')]
    obs = [json.loads(p.read_text()) for p in (OUT / 'observation_targets').glob('*_H1.json')]
    assert len(caps) == 16 and len(obs) == 48
    summary = {'diagnostic_only': True, 'test_split_accessed': False, 'capacity': {},
               'observation_targets': {}, 'controlled': {}, 'normmatched_support': {},
               'temporal_probe': {'conditions': len(caps), 'nonzero_frames_per_probe':
                                  [len(r['direct_temporal_sensitivity']['nonzero_frame_indices']) for r in caps],
                                  'scope': 'Direct adapter residual, not full DuoMo context'},
               'limitations': ['Single trained initialization; internal validation; synthetic occlusion.',
                               'Expanded fast features are untrained; no claim about meta-trained larger capacity.',
                               'GT2D and 3D-oracle interventions use labels and are not deployable.',
                               'Rectangular body-following masks can erase other body parts.',
                               'Person ROI crops are not the complete original scene.']}
    for name in caps[0]['variants']:
        summary['capacity'][name] = stats([(r['source_group'], r['clip_id'],
                                           r['variants'][name]['trace'][-1]['gain_mm']) for r in caps])
    for name in ['gt2d_lr1', 'gt2d_lr10']:
        summary['observation_targets'][name] = stats([
            (r['source_group'], r['clip_id'], r['variants'][name]['trace'][-1]['gain_mm']) for r in obs])
        selfname = 'self_lr' + name.split('lr')[-1]
        summary['observation_targets'][name]['paired_gain_over_estimated_2d'] = stats([
            (r['source_group'], r['clip_id'], r['variants'][name]['trace'][-1]['gain_mm'] -
             (phase1[r['task_id']]['base_metrics']['erased_pve_mm'] -
              phase1[r['task_id']]['variants'][selfname]['trace'][-1]['metrics']['erased_pve_mm']))
            for r in obs])
    plan = json.loads((OUT / 'controlled/plan.json').read_text())
    lookup = {j['task_id']: j for j in plan['jobs']}
    records = [json.loads(p.read_text()) for p in (OUT / 'controlled/cases').glob('*/diagnostics.json')]
    assert len(records) == 64 and all(r['status'] == 'complete' for r in records)
    groups = {}
    for r in records:
        job = lookup[r['task_id']]
        groups.setdefault(job['condition_id'], {})[job['support_mode']] = r
    assert len(groups) == 16 and all(set(rs) == set(MODES) for rs in groups.values())
    summary['controlled']['conditions'] = len(groups)
    summary['controlled']['status_counts'] = {'complete': len(records)}
    for update in ['self_lr1', 'self_lr10']:
        sub = {'fully_paired_conditions': len(groups), 'excluded_condition_ids': [],
               'modes': {}, 'factorial_effects': {}}
        for mode in MODES:
            sub['modes'][mode] = stats([
                (rs[mode]['source_group'], rs[mode]['clip_id'], rs[mode]['base_metrics']['erased_pve_mm'] -
                 rs[mode]['variants'][update]['trace'][-1]['metrics']['erased_pve_mm']) for rs in groups.values()])
            sub['modes'][mode]['selected_gain'] = stats([
                (rs[mode]['source_group'], rs[mode]['clip_id'], rs[mode]['base_metrics']['erased_pve_mm'] -
                 rs[mode]['variants'][update]['selected_metrics']['erased_pve_mm']) for rs in groups.values()])
        for name, (a, b) in EFFECTS.items():
            sub['factorial_effects'][name] = stats([
                (rs[a]['source_group'], rs[a]['clip_id'],
                 rs[b]['variants'][update]['trace'][-1]['metrics']['erased_pve_mm'] -
                 rs[a]['variants'][update]['trace'][-1]['metrics']['erased_pve_mm']) for rs in groups.values()])
        summary['controlled'][update] = sub
    norm = [json.loads(p.read_text()) for p in (OUT / 'controlled/normmatched').glob('*_D*.json')]
    assert len(norm) == 16
    for lr in ['lr1', 'lr10']:
        sub = {'modes': {}, 'factorial_effects': {}, 'update_budget': 'Mean initial self-gradient norm of four strategies, fixed every step; no labels'}
        for mode in MODES:
            sub['modes'][mode] = stats([(r['source_group'], r['clip_id'], r['modes'][mode][lr][-1]['gain_mm']) for r in norm])
        for name, (a, b) in EFFECTS.items():
            sub['factorial_effects'][name] = stats([(r['source_group'], r['clip_id'],
                                                   r['modes'][a][lr][-1]['gain_mm'] - r['modes'][b][lr][-1]['gain_mm']) for r in norm])
        summary['normmatched_support'][lr] = sub
    audits = [json.loads(p.read_text()) for p in (OUT / 'controlled/mask_review').glob('*_D*.json')]
    summary['mask_audit'] = {'conditions': len(audits), 'declared_parts_not_anatomical_ground_truth': True}
    for part in ['legs', 'arms']:
        selected = [r for r in audits if f'_{part}_D' in r['condition_id']]
        vals = [r['deployment_desired_part_fraction'] for r in selected]
        summary['mask_audit'][part] = {'conditions': len(selected), 'desired_fraction_of_all_gt_erased_points_min_median_max':
                                     [float(np.min(vals)), float(np.median(vals)), float(np.max(vals))]}
    raster = {}
    for job in plan['jobs']:
        for iv in job['metadata']['pixel_plan']['support_intervals']:
            key = str(iv['requested_seconds'])
            raster.setdefault(key, []).append(iv['raster_frames'] / (iv['stop_frame'] - iv['first_frame']))
    summary['mask_audit']['raster_frame_coverage'] = {k: {'supports': len(v), 'min_median_max':
                                                        [float(np.min(v)), float(np.median(v)), float(np.max(v))]} for k, v in raster.items()}
    d.write(OUT / 'integrated_summary.json', summary)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    ss = json.loads((OUT / 'summary.json').read_text())
    x = np.array([0, 1]); width = .25
    for offset, label, color, values in [
        (-1, 'Estimated 2D', '#4b86bb', [ss['variants'][n]['fixed_final']['equal_source_mean_gain_mm'] for n in ['self_lr1', 'self_lr10']]),
        (0, 'GT2D diagnostic', '#679d51', [summary['observation_targets'][n]['mean_equal_source'] for n in ['gt2d_lr1', 'gt2d_lr10']]),
        (1, '3D diagnostic', '#b88b30', [ss['variants'][n]['fixed_final']['equal_source_mean_gain_mm'] for n in ['oracle_normmatched_lr1', 'oracle_normmatched_lr10']])]:
        axs[0].bar(x + offset * width, values, width=width, color=color, label=label)
    axs[0].set_xticks(x, ['LR x1', 'LR x10'])
    axs[0].set(title='Target/direction probes (16 sources)', ylabel='Gain over static (mm)')
    axs[0].axhline(0, color='gray'); axs[0].legend()
    for oracle, style, label in [(False, 'o-', 'Self'), (True, 's-', '3D diagnostic')]:
        vals = [summary['capacity'][f'width{w}_' + ('oracle' if oracle else 'self') + '_lr10']['mean_equal_source'] for w in [128, 512, 1024]]
        axs[1].plot([49152, 196608, 393216], vals, style, label=label)
    axs[1].set(title='Capacity probe: untrained added coordinates', xlabel='Fast parameters', ylabel='Norm-matched x10 gain (mm)')
    axs[1].legend(); axs[1].axhline(0, color='gray')
    sub = summary['normmatched_support']['lr1']
    means = np.array([sub['modes'][m]['mean_equal_source'] for m in MODES])
    ci = np.array([sub['modes'][m]['source_bootstrap_95_ci'] for m in MODES])
    axs[2].bar(range(4), means, color=['#258977', '#5da6ba', '#bc9567', '#9d797f'])
    axs[2].errorbar(range(4), means, yerr=np.stack([means-ci[:, 0], ci[:, 1]-means]), fmt='none', color='black', capsize=3)
    axs[2].set_xticks(range(4), ['Part+time', 'Part only', 'Time only', 'Neither'], rotation=25)
    axs[2].set(title='Support transfer: equal update norm (8 sources)', ylabel='Step-3 x1 gain (mm)')
    axs[2].axhline(0, color='gray')
    fig.tight_layout(); fig.savefig(OUT / 'integrated_diagnostics.png', dpi=180); plt.close(fig)
    print(json.dumps({'normmatched_effects': summary['normmatched_support']['lr1']['factorial_effects'],
                      'mask_audit': summary['mask_audit']}, indent=2))


if __name__ == '__main__':
    main()
