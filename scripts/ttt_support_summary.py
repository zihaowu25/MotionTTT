"""CPU aggregation for the fixed support-count diagnostic, never online labels.

Reads sealed horizon-evaluator JSON, prediction sidecars, and online provenance.
It does not load a model, prediction array, fast weight, or three-dimensional GT.
Unavailable N-support inputs remain NA in the fixed-panel primary analysis.
Common-eligible and verified frozen-fallback policies are separate sensitivities.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'assets/runs/ttt_support_count_v1'
COUNTS = (1, 2, 4, 8)
FIXED_K = (3, 10)
BUDGET_K = {1: 24, 2: 12, 4: 6, 8: 3}
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261028
WIN_EPS_MM = .001
MAIN = {'bedlam': 'PVE_H_Full_mm', 'emdb': 'MVE_mm'}
METRICS = {
    'bedlam': ['PVE_H_Full_mm', 'PVE_Clear_Full_mm', 'PVE_All_Full_mm',
               'PVE_H_595_mm', 'PVE_Clear_595_mm', 'PVE_All_595_mm',
               'VelocityError_mm_s', 'AccelError_mm_s2', 'Jerk_m_s3'],
    'emdb': ['MVE_mm', 'MPJPE_mm', 'PA_MVE_mm', 'PA_MPJPE_mm',
             'VelocityError_mm_s', 'AccelError_mm_s2', 'Jerk_m_s3',
             'PVE_H_Full_mm', 'PVE_Clear_Full_mm'],
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    keys = sorted({k for row in rows for k in row})
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(stream.getvalue())
    tmp.replace(path)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values and all(finite(v) for v in values) else None


def unit(case):
    return str(case['source_group'] if case['dataset'] == 'bedlam' else case['subject'])


def groups(cases, values):
    result = defaultdict(list)
    for case in cases:
        result[unit(case)].append(values.get(case['name']))
    return {key: mean(v) for key, v in sorted(result.items())}


def ci95(values):
    values = list(values)
    if not values or not all(finite(v) for v in values):
        return None
    x = np.asarray(values, float)
    index = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(x), size=(BOOTSTRAP_DRAWS, len(x)))
    return [float(v) for v in np.quantile(x[index].mean(1), [.025, .975])]


def grouped_fraction(cases, values):
    values = {key: float(v) if v is not None else None for key, v in values.items()}
    result = groups(cases, values)
    return dict(rate=mean(result.values()), ci95=ci95(result.values()), by_group=result)


def tail(cases, degradation):
    if not cases or not all(finite(degradation.get(c['name'])) for c in cases):
        return dict(p90_mm=None, p95_mm=None, max_mm=None)
    counts = defaultdict(int)
    for case in cases:
        counts[unit(case)] += 1
    pairs = sorted((float(degradation[c['name']]),
                    1 / (len(counts) * counts[unit(c)])) for c in cases)
    values = np.asarray([v for v, _ in pairs])
    cumulative = np.cumsum([w for _, w in pairs])
    return dict(p90_mm=float(values[min(np.searchsorted(cumulative, .9), len(values) - 1)]),
                p95_mm=float(values[min(np.searchsorted(cumulative, .95), len(values) - 1)]),
                max_mm=float(values[-1]))


def metric_summary(cases, points, metric):
    values = {c['name']: points[c['name']]['metrics'].get(metric) for c in cases}
    grouped = groups(cases, values)
    return dict(mean=mean(grouped.values()), ci95=ci95(grouped.values()), by_group=grouped,
                defined_cases=sum(finite(v) for v in values.values()),
                defined_groups=sum(finite(v) for v in grouped.values()),
                expected_cases=len(cases), expected_groups=len(grouped))


def contrast(cases, candidate, reference, metric):
    gains = {}
    for case in cases:
        name = case['name']
        a, b = candidate[name]['metrics'].get(metric), reference[name]['metrics'].get(metric)
        gains[name] = float(b - a) if finite(a) and finite(b) else None
    grouped = groups(cases, gains)
    degradation = {name: -gain if finite(gain) else None for name, gain in gains.items()}
    wins = {name: gain > WIN_EPS_MM if finite(gain) else None for name, gain in gains.items()}
    severe = {name: value > 5 if finite(value) else None for name, value in degradation.items()}
    group_wins = [float(v > WIN_EPS_MM) if finite(v) else None for v in grouped.values()]
    return dict(gain_mm=mean(grouped.values()), gain_ci95=ci95(grouped.values()),
                gain_by_group=grouped, gain_by_case=gains,
                group_win_rate=mean(group_wins), group_win_ci95=ci95(group_wins),
                group_tie_rate=mean([float(abs(v) <= WIN_EPS_MM) if finite(v) else None for v in grouped.values()]),
                condition_win_rate_group_weighted=grouped_fraction(cases, wins),
                condition_gain_ge_0p1mm_rate_group_weighted=grouped_fraction(cases, {
                    name: gain >= .1 if finite(gain) else None for name, gain in gains.items()}),
                severe_degradation_gt5mm_group_weighted=grouped_fraction(cases, severe),
                degradation_tail=tail(cases, degradation),
                case_count=len(cases), group_count=len(grouped),
                fixed_denominator=True, gain_definition='reference error minus candidate error')


def _first_number(*values):
    return next((float(v) for v in values if finite(v)), None)


def load_folder(run, backbone, case, count):
    folder = run / 'predictions' / backbone / case['name'] / f'n{count:02d}'
    receipt = read(folder / 'online_receipt.json') if (folder / 'online_receipt.json').exists() else {}
    trace = read(folder / 'trace.json') if (folder / 'trace.json').exists() else {}
    binding = read(folder / 'binding.json') if (folder / 'binding.json').exists() else {}
    input_info = read(folder / 'input.json') if (folder / 'input.json').exists() else {}
    prep_path = run / 'prepared' / backbone / case['name'] / 'receipt.json'
    prepared = read(prep_path) if prep_path.exists() else {}
    extra = receipt.get('extra', {})
    online = binding.get('online', {})
    for value in [receipt.get('requested_supports'), extra.get('requested_supports'),
                  extra.get('support_count_requested'), extra.get('requested_support_count'),
                  online.get('requested_supports'), online.get('support_count'),
                  online.get('support_count_requested')]:
        if value is not None and int(value) != count:
            raise ValueError(f'Support-count provenance mismatch: {folder}: {value} != {count}')
    prefix = extra.get('selected_support_indices', extra.get('support_indices',
        online.get('selected_support_indices')))
    available = _support_count(prepared, extra)
    prefix_length = min(count, available) if available is not None else count
    allowed_prefixes = [list(range(prefix_length))]
    if available is not None and available < count:
        allowed_prefixes.append([])
    if prefix is not None and list(prefix) not in allowed_prefixes:
        raise ValueError('Requested/available support prefix changed: ' + str(folder))
    return dict(folder=folder, receipt=receipt, trace=trace, binding=binding,
                prepared=prepared, prepared_path=prep_path, extra=extra, input_info=input_info)


def load_point(run, backbone, case, count, k, folder_state, verify_files=False):
    metric_path = run / 'evaluation' / backbone / case['name'] / f'n{count:02d}' / f'k{k:02d}.json'
    snapshot_path = folder_state['folder'] / f'k{k:02d}.json'
    empty = {name: None for name in METRICS[case['dataset']]}
    if not metric_path.exists() or not snapshot_path.exists():
        return dict(artifact_complete=False, status='pending', metric_eligible=False,
                    metrics=empty, raw_metrics=empty, snapshot={}, metric_path=str(metric_path),
                    snapshot_path=str(snapshot_path), fallback_base_verified=False)
    record, snapshot = read(metric_path), read(snapshot_path)
    expected_case_sha = sha(run / 'cases' / (case['name'] + '.json'))
    checks = dict(case=case['name'], backbone=backbone, step=k, dataset=case['dataset'])
    for key, expected in checks.items():
        if record.get(key) != expected:
            raise ValueError(f'Metric identity mismatch: {metric_path}: {key}')
    if record.get('case_sha256') != expected_case_sha:
        raise ValueError('Metric case SHA mismatch: ' + str(metric_path))
    if not snapshot.get('complete') or not snapshot.get('root_exact'):
        raise ValueError('Unsealed prediction or changed root: ' + str(snapshot_path))
    if snapshot.get('labels_read_online', snapshot.get('online_labels_read', False)):
        raise ValueError('Online label boundary violated: ' + str(snapshot_path))
    if folder_state['binding'] and snapshot.get('binding_sha256') != digest(folder_state['binding']):
        raise ValueError('Prediction binding differs from the N-specific input/configuration: ' + str(snapshot_path))
    for value in [snapshot.get('requested_supports'), snapshot.get('support_count_requested')]:
        if value is not None and int(value) != count:
            raise ValueError('Prediction N differs from its folder: ' + str(snapshot_path))
    if record.get('prediction_sha256') != snapshot.get('prediction_sha256'):
        raise ValueError('Metric/prediction SHA mismatch: ' + str(metric_path))
    if record.get('prediction_receipt_sha256') != sha(snapshot_path):
        raise ValueError('Prediction sidecar changed after evaluation: ' + str(snapshot_path))
    if record.get('prediction_status', 'ready') != snapshot.get('status', 'ready'):
        raise ValueError('Evaluator/snapshot status mismatch: ' + str(metric_path))
    if verify_files and sha(snapshot_path.with_suffix('.npz')) != snapshot['prediction_sha256']:
        raise ValueError('Prediction file SHA mismatch: ' + str(snapshot_path))
    status = snapshot.get('status', 'ready')
    eligible = bool(snapshot.get('metric_eligible', status != 'unavailable')) and status != 'unavailable'
    if status == 'unavailable' and snapshot.get('metric_eligible') is not False:
        raise ValueError('Unavailable support prediction lacks metric_eligible=false: ' + str(snapshot_path))
    raw = {name: record.get('metrics', {}).get(name) for name in METRICS[case['dataset']]}
    if record.get('status') != 'ready':
        return dict(artifact_complete=False, status='pending_evaluation', metric_eligible=False,
                    metrics=empty, raw_metrics=raw, snapshot=snapshot, metric_path=str(metric_path),
                    snapshot_path=str(snapshot_path), fallback_base_verified=False)
    return dict(artifact_complete=True, status=status, metric_eligible=eligible,
                metrics=raw if eligible else empty, raw_metrics=raw, snapshot=snapshot,
                metric_path=str(metric_path), snapshot_path=str(snapshot_path),
                fallback_base_verified=False,
                actual_updates=snapshot.get('actual_updates', k if status == 'ready' else None),
                prediction_sha256=snapshot['prediction_sha256'],
                failure=snapshot.get('failure', snapshot.get('fallback_reason')),
                metric_sha256=sha(metric_path), snapshot_sha256=sha(snapshot_path))


def verified_operational(point, baseline):
    """Only an actual byte-identical frozen output can fill unavailable metrics."""
    result = dict(point)
    if point['status'] in ['unavailable', 'fallback']:
        exact = bool(point.get('prediction_sha256') and baseline.get('prediction_sha256')
                     and point['prediction_sha256'] == baseline['prediction_sha256'])
        result['fallback_base_verified'] = exact
        if point['status'] == 'unavailable':
            result['metrics'] = dict(baseline['metrics']) if exact else {k: None for k in point['metrics']}
    return result


def common_eligible(cases, candidate, reference):
    """Use identical complete groups in both arms of the sensitivity analysis."""
    membership = defaultdict(list)
    for case in cases:
        membership[unit(case)].append(case)
    selected, excluded = [], []
    for group, members in membership.items():
        ok = all(candidate[c['name']]['artifact_complete'] and reference[c['name']]['artifact_complete']
                 and candidate[c['name']]['metric_eligible'] and reference[c['name']]['metric_eligible']
                 and candidate[c['name']]['status'] == reference[c['name']]['status'] == 'ready'
                 for c in members)
        (selected if ok else excluded).extend(members)
    return selected, excluded


def _support_count(prepared, extra):
    value = next((v for v in [prepared.get('available_supports'), extra.get('available_supports'),
                  extra.get('support_count_available')] if v is not None), None)
    if isinstance(value, list):
        return len(value)
    return int(value) if finite(value) else None


def _supports(prepared):
    supports = prepared.get('supports', prepared.get('support', []))
    return supports if isinstance(supports, list) else []


def costs_for_point(state, point, count, k):
    rows = [r for r in state['trace'].get('rows', []) if int(r.get('step', 0)) <= k]
    actual = point.get('actual_updates')
    if actual is None and k == 0:
        actual = 0
    adaptation = (sum(float(r['seconds']) for r in rows)
                  if rows and all(finite(r.get('seconds')) for r in rows)
                  else 0. if k == 0 or actual == 0 else None)
    extra = state['extra']
    generation = _first_number(point.get('snapshot', {}).get('seconds'))
    available = _support_count(state['prepared'], extra)
    supports = _supports(state['prepared'])[:count]
    coverage = state.get('input_info', {}).get('coverage', extra.get('coverage', {}))
    actual_supports = coverage.get('per_support', [])
    target_counts = [s.get('target_count') for s in actual_supports]
    anchor_counts = [s.get('anchor_count') for s in actual_supports]
    prefix_construction = [s.get('construction_seconds', s.get('seconds')) for s in supports
                           if not s.get('reused_original', s.get('reused', False))]
    final_cursor = state['receipt'].get('target_k', state['receipt'].get('step'))
    end_to_end = _first_number(extra.get('end_to_end_seconds'), extra.get('seconds')) if final_cursor == k else None
    snap = point.get('snapshot', {})
    actual_calls = _first_number(snap.get('actual_autograd_calls'), snap.get('autograd_calls'), snap.get('support_sampler_backward_calls'))
    if actual_calls is None and final_cursor == k:
        actual_calls = _first_number(extra.get('actual_autograd_calls'), extra.get('autograd_calls'), extra.get('support_sampler_backward_calls'))
    if actual_calls is None and rows and all(finite(r.get('support_sampler_backward_calls')) for r in rows):
        actual_calls = float(sum(r['support_sampler_backward_calls'] for r in rows))
    forward_views = _first_number(snap.get('support_forward_views'))
    backward_views = _first_number(snap.get('support_equivalent_backward_views'))
    if final_cursor == k:
        forward_views = _first_number(forward_views, extra.get('support_forward_views'))
        backward_views = _first_number(backward_views, extra.get('support_equivalent_backward_views'))
    if forward_views is None and rows and all(finite(r.get('support_forward_views')) for r in rows):
        forward_views = float(sum(r['support_forward_views'] for r in rows))
    if backward_views is None and rows and all(finite(r.get('support_equivalent_backward_views')) for r in rows):
        backward_views = float(sum(r['support_equivalent_backward_views'] for r in rows))
    if k == 0:
        actual_calls = forward_views = backward_views = 0.
    last = rows[-1] if rows else {}
    chunk_size = int(state['binding'].get('online', {}).get('chunk_size', 2))
    return dict(nominal_support_equivalent_backward_views=count * k,
                nominal_autograd_calls=math.ceil(count / chunk_size) * k,
                actual_updates=actual,
                successful_support_equivalent_backward_views=count * int(actual) if finite(actual) else None,
                actual_autograd_calls=actual_calls,
                actual_support_forward_views=forward_views,
                actual_support_equivalent_backward_views=backward_views,
                final_support_loss=_first_number(last.get('loss'), last.get('support_loss')),
                final_aggregate_gradient_norm=_first_number(last.get('gradient_norm')),
                final_weight_norm=_first_number(last.get('weight_norm')),
                final_weight_rms=_first_number(last.get('weight_rms')),
                support_count_available=available,
                prefix_adaptation_seconds=adaptation,
                snapshot_generation_seconds=generation,
                prefix_adaptation_plus_final_generation_seconds=(adaptation + generation)
                    if finite(adaptation) and finite(generation) else None,
                measured_worker_end_to_end_seconds=end_to_end,
                worker_cached_input_load_seconds=_first_number(extra.get('input_prepare_seconds')),
                worker_input_prepare_reused=extra.get('input_prepare_reused'),
                worker_initialization_seconds=_first_number(extra.get('initialization_seconds'), extra.get('init_seconds')),
                worker_peak_memory_gib=_first_number(extra.get('peak_memory_gib'), extra.get('peak_gib')),
                prefix_new_support_construction_seconds=mean(prefix_construction) * len(prefix_construction)
                    if prefix_construction and all(finite(x) for x in prefix_construction) else None,
                target_counts=target_counts, anchor_counts=anchor_counts,
                unique_target_count=coverage.get('unique_target_count'),
                summed_target_count=coverage.get('summed_target_count'),
                unique_anchor_count=coverage.get('unique_anchor_count'),
                coverage_source=('input.json actual post-restrict online coverage' if state.get('input_info', {}).get('coverage') is not None
                    else 'receipt.extra actual post-restrict coverage' if extra.get('coverage') is not None else 'pending actual coverage'),
                preparation_raw_target_counts=[s.get('target_count',s.get('targets')) for s in supports],
                preparation_raw_anchor_counts=[s.get('anchor_count',s.get('anchors')) for s in supports])


def aggregate_costs(costs):
    keys = ['nominal_support_equivalent_backward_views', 'nominal_autograd_calls', 'actual_autograd_calls',
            'actual_support_forward_views', 'actual_support_equivalent_backward_views', 'successful_support_equivalent_backward_views',
            'final_support_loss', 'final_aggregate_gradient_norm', 'final_weight_norm', 'final_weight_rms',
            'unique_target_count', 'summed_target_count', 'unique_anchor_count',
            'actual_updates', 'prefix_adaptation_seconds', 'snapshot_generation_seconds',
            'prefix_adaptation_plus_final_generation_seconds', 'measured_worker_end_to_end_seconds',
            'worker_initialization_seconds', 'worker_cached_input_load_seconds', 'worker_peak_memory_gib',
            'prefix_new_support_construction_seconds']
    result = {}
    for key in keys:
        values = [row.get(key) for row in costs.values()]
        result[key] = dict(case_mean=mean(values),
                           sum=float(sum(values)) if values and all(finite(x) for x in values) else None,
                           defined_cases=sum(finite(x) for x in values), expected_cases=len(values))
    return result


def make_row(cases, all_points, states, count, k, reference_k, mode):
    dataset = cases[0]['dataset']
    point = {c['name']: all_points[(count, k)][c['name']] for c in cases}
    reference = {c['name']: all_points[(2, reference_k)][c['name']] for c in cases}
    baseline = {c['name']: all_points[(count, 0)][c['name']] for c in cases}
    reference_baseline = {c['name']: all_points[(2, 0)][c['name']] for c in cases}
    main_metric = MAIN[dataset]
    summary = {m: metric_summary(cases, point, m) for m in METRICS[dataset]}
    paired_n2 = {m: contrast(cases, point, reference, m) for m in METRICS[dataset]}
    paired_zero = {m: contrast(cases, point, baseline, m) for m in METRICS[dataset]}
    selected, excluded = common_eligible(cases, point, reference)
    sensitivity = dict(case_count=len(selected), group_count=len({unit(c) for c in selected}),
        included_cases=[c['name'] for c in selected], excluded_cases=[c['name'] for c in excluded],
        same_cases_in_both_arms=True, complete_groups_only=True,
        comparison={m: contrast(selected, point, reference, m) for m in METRICS[dataset]} if selected else {})
    operational = {c['name']: verified_operational(point[c['name']], baseline[c['name']]) for c in cases}
    operational_reference = {c['name']: verified_operational(reference[c['name']], reference_baseline[c['name']]) for c in cases}
    op_replacements = [c['name'] for c in cases if point[c['name']]['status'] == 'unavailable'
                       and operational[c['name']]['fallback_base_verified']]
    costs = {c['name']: costs_for_point(states[(c['name'], count)], point[c['name']], count, k) for c in cases}
    ready = {c['name']: point[c['name']]['artifact_complete'] for c in cases}
    available = {c['name']: point[c['name']]['metric_eligible'] and point[c['name']]['artifact_complete'] for c in cases}
    successful = {c['name']: point[c['name']]['status'] == 'ready' and point[c['name']]['metric_eligible']
                  and point[c['name']]['artifact_complete'] for c in cases}
    numeric_failure = {c['name']: point[c['name']]['status'] == 'fallback' for c in cases}
    unavailable = [c['name'] for c in cases if point[c['name']]['status'] == 'unavailable']
    return dict(mode=mode, N=count, K=k, reference_N=2, reference_K=reference_k,
        nominal_support_equivalent_backward_views=count * k, primary_metric=main_metric,
        artifact_complete=all(ready.values()), case_count=len(cases), group_count=len({unit(c) for c in cases}),
        group_key='source_group' if dataset == 'bedlam' else 'subject', fixed_denominator=True,
        metrics={m: v['mean'] for m, v in summary.items()}, metric_summaries=summary,
        paired_vs_n2=paired_n2, paired_vs_k0=paired_zero,
        common_eligible_sensitivity=sensitivity,
        operational_frozen_fallback_secondary=dict(
            not_evidence_of_N_support_success=True, replacement_cases=op_replacements,
            metrics={m: metric_summary(cases, operational, m)['mean'] for m in METRICS[dataset]},
            paired_vs_n2={m: contrast(cases, operational, operational_reference, m) for m in METRICS[dataset]}),
        availability=dict(defined_metric_cases=sum(available.values()), successful_cases=sum(successful.values()),
            artifact_cases=sum(ready.values()), unavailable_cases=unavailable,
            numeric_fallback_cases=[c['name'] for c in cases if numeric_failure[c['name']]],
            pending_cases=[c['name'] for c in cases if not ready[c['name']]],
            metric_availability_group_weighted=grouped_fraction(cases, available),
            successful_update_group_weighted=grouped_fraction(cases, successful),
            numeric_fallback_rate_group_weighted=grouped_fraction(cases, numeric_failure)),
        costs=aggregate_costs(costs), per_case_costs=costs)


def summarize(run=DEFAULT_RUN, verify_files=False):
    run = Path(run).resolve()
    panel, design = read(run / 'panel.json'), read(run / 'design.json')
    panel_sha = sha(run / 'panel.json')
    if design['panel_sha256'] != panel_sha:
        raise ValueError('Fixed panel SHA differs from the sealed support-count design')
    cases = panel['cases']
    if len(cases) != 24 or len([c for c in cases if c['dataset'] == 'bedlam']) != 16:
        raise ValueError('Expected the fixed 16 BEDLAM plus 8 EMDB panel')
    if list(design['support_counts']) != list(COUNTS) or list(design['fixed_K']) != list(FIXED_K):
        raise ValueError('Support-count diagnostic configurations changed')
    if {int(n): k for n, k in design['equal_budget_K'].items()} != BUDGET_K:
        raise ValueError('Equal support-call budget configurations changed')
    models, flat, detail, prep_rows = {}, [], [], []
    expected_files = 2 * len(cases) * sum(len({0, *FIXED_K, BUDGET_K[n]}) for n in COUNTS)
    artifact_count = 0
    for backbone in ['duomo', 'genmo']:
        states, points = {}, {}
        for count in COUNTS:
            for case in cases:
                state = load_folder(run, backbone, case, count)
                states[(case['name'], count)] = state
                for k in sorted({0, *FIXED_K, BUDGET_K[count]}):
                    point = load_point(run, backbone, case, count, k, state, verify_files)
                    points.setdefault((count, k), {})[case['name']] = point
                    artifact_count += int(point['artifact_complete'])
                    item = dict(backbone=backbone, dataset=case['dataset'], case=case['name'],
                        source_group=case['source_group'], subject=case['subject'], part=case['part'],
                        N=count, K=k, prediction_status=point['status'],
                        metric_eligible=point['metric_eligible'], artifact_complete=point['artifact_complete'],
                        actual_updates=point.get('actual_updates'),
                        prediction_sha256=point.get('prediction_sha256'), failure=point.get('failure'))
                    item.update(point['metrics'])
                    item.update({'raw_evaluator__' + key: value for key, value in point['raw_metrics'].items()})
                    item.update(costs_for_point(state, point, count, k))
                    for key in ['target_counts', 'anchor_counts', 'preparation_raw_target_counts', 'preparation_raw_anchor_counts']:
                        item[key] = json.dumps(item[key])
                    detail.append(item)
                supports = _supports(state['prepared'])[:count]
                coverage = state.get('input_info', {}).get('coverage', state['extra'].get('coverage', {}))
                prep_rows.append(dict(backbone=backbone,case=case['name'],N=count,
                    available_supports=_support_count(state['prepared'], state['extra']),
                    preparation_raw_target_counts=json.dumps([s.get('target_count',s.get('targets')) for s in supports]),
                    preparation_raw_anchor_counts=json.dumps([s.get('anchor_count',s.get('anchors')) for s in supports]),
                    post_restrict_target_counts=json.dumps([s.get('target_count') for s in coverage.get('per_support',[])]),
                    post_restrict_anchor_counts=json.dumps([s.get('anchor_count') for s in coverage.get('per_support',[])]),
                    post_restrict_unique_target_count=coverage.get('unique_target_count'),
                    post_restrict_unique_anchor_count=coverage.get('unique_anchor_count'),
                    shared_bank_total_seconds=_first_number(state['prepared'].get('total_seconds'),state['prepared'].get('seconds')),
                    prepared_receipt_sha256=sha(state['prepared_path']) if state['prepared_path'].exists() else None,
                    additional_coverage_json=json.dumps(coverage,sort_keys=True)))
        baseline_identity = {}
        for case in cases:
            hashes = {str(n): points[(n, 0)][case['name']].get('prediction_sha256') for n in COUNTS
                      if points[(n, 0)][case['name']]['artifact_complete']}
            if len(set(hashes.values())) > 1:
                raise ValueError('Frozen K0 differs across support counts: ' + backbone + '/' + case['name'])
            baseline_identity[case['name']] = dict(available_N=list(hashes), sha256=next(iter(hashes.values()), None), exact=len(hashes)==4)
        domains = {}
        for dataset in ['bedlam', 'emdb']:
            selected = [c for c in cases if c['dataset'] == dataset]
            rows = [make_row(selected, points, states, n, k, k, 'fixed_K')
                    for k in FIXED_K for n in COUNTS]
            rows += [make_row(selected, points, states, n, BUDGET_K[n], 12, 'equal_support_calls_24')
                     for n in COUNTS]
            domains[dataset] = dict(primary_metric=MAIN[dataset], rows=rows,
                case_count=len(selected), group_count=len({unit(c) for c in selected}),
                complete=all(r['artifact_complete'] for r in rows))
            for row in rows:
                item = dict(backbone=backbone,dataset=dataset,mode=row['mode'],N=row['N'],K=row['K'],
                    reference_N=2,reference_K=row['reference_K'],case_count=row['case_count'],group_count=row['group_count'],
                    complete=row['artifact_complete'],successful_cases=row['availability']['successful_cases'],
                    unavailable_cases=len(row['availability']['unavailable_cases']),
                    numeric_fallback_cases=len(row['availability']['numeric_fallback_cases']))
                for metric, value in row['metrics'].items():
                    item[metric]=value
                    for label, key in [('n2','paired_vs_n2'),('k0','paired_vs_k0')]:
                        stat=row[key][metric]
                        for field in ['gain_mm','group_win_rate','group_tie_rate']:
                            item[f'{label}__{field}__{metric}']=stat[field]
                        interval=stat['gain_ci95']
                        item[f'{label}__gain_ci95_low__{metric}']=interval[0] if interval else None
                        item[f'{label}__gain_ci95_high__{metric}']=interval[1] if interval else None
                    item['operational_fallback__'+metric]=row['operational_frozen_fallback_secondary']['metrics'][metric]
                primary=row['paired_vs_n2'][MAIN[dataset]]
                item['severe_gt5mm_rate_vs_n2']=primary['severe_degradation_gt5mm_group_weighted']['rate']
                item['severe_gt5mm_rate_vs_k0']=row['paired_vs_k0'][MAIN[dataset]]['severe_degradation_gt5mm_group_weighted']['rate']
                for key, values in row['costs'].items():
                    item['cost_case_mean__'+key]=values['case_mean']
                subset=row['common_eligible_sensitivity']
                item['common_eligible_case_count']=subset['case_count']
                item['common_eligible_group_count']=subset['group_count']
                item['common_eligible_gain_vs_n2']=subset['comparison'].get(MAIN[dataset],{}).get('gain_mm')
                flat.append(item)
        models[backbone]=dict(domains=domains,baseline_identity_across_N=baseline_identity,complete=all(d['complete'] for d in domains.values()))
    result=dict(schema_version='ttt_support_count_summary_v1',models=models,
        complete=all(m['complete'] for m in models.values()),generated_unix=time.time(),
        panel_sha256=panel_sha,design_sha256=sha(run/'design.json'),source_sha256=sha(__file__),
        design=design,artifact_count=artifact_count,expected_artifact_count=expected_files,
        prediction_files_rehashed=verify_files,
        bootstrap=dict(draws=BOOTSTRAP_DRAWS,seed=BOOTSTRAP_SEED,interval='unadjusted percentile95',
            unit='BEDLAM source_group / EMDB subject',paired=True,exploratory=True,
            no_independent_benchmark_or_confirmatory_test=True),
        win_definition=f'Group/case reference-minus-candidate gain > {WIN_EPS_MM} mm; ties within that tolerance',
        limitations=[
            'Observed fixed diagnostic panel and one formal Meta seed; no independent generalization or convergence claim.',
            'N1 uses support0 only. N also changes support evidence quantity/diversity and potentially geometry, target counts and gradients.',
            'A was Meta-trained with N2/K3; N4/N8 and other K are update-distribution extrapolations, not retrained methods.',
            'The 24-view budget equalizes N*K support-equivalent sampling/backpropagation views, not autograd invocations. Chunk means use one backward per chunk; actual autograd calls, forward views and wall time are reported separately. Frontend, export, initialization and hardware costs are not equalized.',
            'Unavailable inputs have NA primary metrics with fixed denominators; common-eligible complete-group and verified frozen-fallback policies are separate sensitivities.',
            'Numerical fallbacks remain flagged even if their frozen error is finite; copied baseline output is not successful N-support adaptation.',
            'Costs from reused prepared caches are not a fresh end-to-end RGB pipeline benchmark; shared max8 preparation is not multiplied by N/K rows. Worker peak VRAM covers its whole trajectory, not a distinct measurement at every saved K.',
            'Coverage uses actual post-restrict input.json/receipt masks; raw preparation counts are separate, including reused original0/1 that may contain candidates later excluded as outside the image.',
            'BEDLAM native hidden/root definitions differ between the two integrations; compare support count within each backbone.',
            'EMDB is known-camera120-frame whole-body evaluation; hidden/clear natural visibility GT is unavailable.',
            'No accuracy threshold or 1mm promotion gate is used in this diagnosis.'],
        raw_metric_policy='Historical evaluator is unchanged; unavailable copied-baseline values are retained only as raw evidence and verified operational fallback secondary.')
    write(run/'summary.json',result)
    write_csv(run/'summary.csv',flat)
    write_csv(run/'case_metrics.csv',detail)
    write_csv(run/'preparation_coverage.csv',prep_rows)
    return result



def gradient_diagnostic(run=DEFAULT_RUN):
    """Final-only CPU reconstruction of g0 from sealed zero-W first SGD updates."""
    import torch
    torch.set_num_threads(1)
    run=Path(run).resolve();panel=read(run/'panel.json');rows=[];grouped={};present=0
    for backbone in ['duomo','genmo']:
        for case in panel['cases']:
            gradients={};evidence={};reasons={}
            for n in COUNTS:
                folder=run/'predictions'/backbone/case['name']/f'n{n:02d}'
                paths=[folder/'fast_weights'/f'W_step{k:04d}.pt' for k in [0,1]]
                if not all(p.exists() and p.with_suffix('.json').exists() for p in paths):
                    reasons[n]='first-step checkpoint or seal is unavailable';continue
                binding=read(folder/'binding.json');states=[]
                for k,path in zip([0,1],paths):
                    seal=read(path.with_suffix('.json'))
                    if sha(path)!=seal['sha256'] or seal['binding_sha256']!=digest(binding):
                        raise ValueError('First-step checkpoint seal mismatch: '+str(path))
                    state=torch.load(path,map_location='cpu',weights_only=False)
                    if state['step']!=k or state['binding']!=binding:
                        raise ValueError('First-step checkpoint identity mismatch: '+str(path))
                    states.append(state)
                present+=1
                zero,one=states
                if not torch.isfinite(zero['weight']).all() or torch.count_nonzero(zero['weight']):
                    raise ValueError('W0 is not exactly finite zero: '+str(paths[0]))
                first=one.get('trace',[])
                if not first or not first[0].get('successful_update',first[0].get('optimizer_updated',False)):
                    reasons[n]='no actual successful first SGD update';continue
                lr=binding['online']['inner_lr']
                if not finite(lr) or lr<=0:raise ValueError('Invalid fixed online SGD learning rate')
                g=-(one['weight'].double().reshape(-1)-zero['weight'].double().reshape(-1))/lr
                if not torch.isfinite(g).all():raise ValueError('Nonfinite first-step reconstructed gradient')
                norm=float(torch.linalg.vector_norm(g))
                recorded=first[0].get('gradient_norm')
                if finite(recorded) and abs(norm-recorded)>max(1e-7,abs(recorded)*1e-5):
                    raise ValueError('W1/LR disagrees with the unclipped SGD gradient norm')
                gradients[n]=g;evidence[n]=dict(gradient_norm=norm,learning_rate=lr,
                    W0_sha256=sha(paths[0]),W1_sha256=sha(paths[1]),binding_sha256=digest(binding))
            for n in COUNTS:
                row=dict(backbone=backbone,case=case['name'],dataset=case['dataset'],
                    source_group=case['source_group'],subject=case['subject'],N=n,
                    gradient_norm=evidence.get(n,{}).get('gradient_norm'),norm_ratio_vs_n2=None,
                    cosine_vs_n2=None,reason=reasons.get(n),evidence=evidence.get(n))
                if n in gradients and 2 in gradients:
                    gn,gr=gradients[n],gradients[2];den=float(torch.linalg.vector_norm(gr))
                    norm=evidence[n]['gradient_norm']
                    if den>0 and norm>0:
                        row.update(norm_ratio_vs_n2=norm/den,
                            cosine_vs_n2=float(torch.clamp(torch.dot(gn,gr)/(norm*den),-1.,1.)),reason=None)
                    else:row['reason']='zero first gradient; cosine or reference norm ratio undefined'
                elif row['reason'] is None:row['reason']='N2 first-step reference unavailable'
                rows.append(row)
    for backbone in ['duomo','genmo']:
        grouped[backbone]={}
        for dataset in ['bedlam','emdb']:
            grouped[backbone][dataset]={}
            cases=[c for c in panel['cases'] if c['dataset']==dataset]
            for n in COUNTS:
                selected=[r for r in rows if r['backbone']==backbone and r['dataset']==dataset and r['N']==n]
                stats={}
                for key in ['gradient_norm','norm_ratio_vs_n2','cosine_vs_n2']:
                    values={r['case']:r[key] for r in selected};gv=groups(cases,values)
                    defined=[v for v in gv.values() if finite(v)]
                    stats[key]=dict(defined_group_mean=mean(defined),defined_group_ci95=ci95(defined),
                        group_count=len(defined),expected_groups=len(gv),
                        defined_cases=sum(finite(v) for v in values.values()),expected_cases=len(cases),
                        by_group=gv,missing_cases=[name for name,v in values.items() if not finite(v)])
                grouped[backbone][dataset][str(n)]=stats
    result=dict(schema_version='ttt_support_first_gradient_diagnostic_v1',generated_unix=time.time(),
        panel_sha256=sha(run/'panel.json'),source_sha256=sha(__file__),rows=rows,groups=grouped,
        checkpoint_pairs_present=present,expected_checkpoint_pairs=2*24*4,
        all_checkpoint_pairs_present=present==2*24*4,labels_loaded=False,GPU_used=False,
        formula='g0 = -(W1-W0)/online_SGD_lr; W0 independently verified exactly zero',
        interpretation='Norm ratio describes update magnitude; cosine describes first-step direction relative to N2. Neither alone proves hidden3D improvement. Missing/unsupported gradients remain NA; available-group means are diagnostic only.')
    write(run/'gradient_step1_diagnostic.json',result)
    write_csv(run/'gradient_step1_diagnostic.csv',
        [{**r,'evidence':json.dumps(r['evidence'],sort_keys=True)} for r in rows])
    return result


def self_test(run):
    cases=[dict(name='a',dataset='bedlam',source_group='S1'),
           dict(name='b',dataset='bedlam',source_group='S1'),
           dict(name='c',dataset='bedlam',source_group='S2')]
    def points(values,statuses=None):
        return {c['name']:dict(metrics={'m':v},artifact_complete=True,metric_eligible=v is not None,
            status=(statuses or {}).get(c['name'],'ready')) for c,v in zip(cases,values)}
    p=points([0,2,9]);r=points([1,3,10]);tests=[]
    assert metric_summary(cases,p,'m')['mean']==5;tests.append('source_equal_not_condition_equal')
    x=contrast(cases,p,r,'m');assert x['gain_mm']==1 and x['gain_ci95']==[1.,1.]
    tests.append('paired_constant_gain_bootstrap')
    unavailable=points([None,2,9],{'a':'unavailable'})
    assert metric_summary(cases,unavailable,'m')['mean'] is None
    assert contrast(cases,unavailable,r,'m')['gain_mm'] is None
    tests.append('unavailable_keeps_fixed_denominator_NA')
    subset,excluded=common_eligible(cases,unavailable,r)
    assert [c['name'] for c in subset]==['c'] and len(excluded)==2
    tests.append('common_eligible_same_complete_group_denominator')
    base=dict(status='ready',prediction_sha256='a',metrics={'m':4})
    unavailable_point=dict(status='unavailable',prediction_sha256='a',metrics={'m':None})
    assert verified_operational(unavailable_point,base)['metrics']['m']==4
    unavailable_point['prediction_sha256']='b'
    assert verified_operational(unavailable_point,base)['metrics']['m'] is None
    tests.append('operational_fallback_requires_exact_frozen_SHA')
    bad=points([7,2,9]);stat=contrast(cases,bad,p,'m')
    assert stat['severe_degradation_gt5mm_group_weighted']['rate']==.25
    tests.append('severe_tail_source_weighted_not_case_weighted')
    assert sum(len({0,*FIXED_K,BUDGET_K[n]}) for n in COUNTS)==15
    assert 24*2*15==720;tests.append('physical_snapshots_deduplicated_720')
    assert all(n*BUDGET_K[n]==24 for n in COUNTS);tests.append('equal_nominal_support_equivalent_views_not_autograd_calls')
    receipt=dict(complete=True,passed=True,tests=tests,source_sha256=sha(__file__),device='CPU only',no_model_labels_or_predictions_loaded=True)
    write(Path(run)/'preflight/summary_tests.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--gradient-diagnostic',action='store_true',help='Final-only CPU W0/W1 first-gradient diagnostic; not run by ordinary monitoring.')
    parser.add_argument('--verify-prediction-files',action='store_true',
        help='Rehash every NPZ for a final audit; default aggregation checks matching sealed JSON and sidecar SHA only.')
    args=parser.parse_args()
    result=(self_test(args.run) if args.self_test else gradient_diagnostic(args.run)
        if args.gradient_diagnostic else summarize(args.run,args.verify_prediction_files))
    print(json.dumps({k:result[k] for k in ['complete','passed','artifact_count','expected_artifact_count'] if k in result}))


if __name__=='__main__':
    main()
