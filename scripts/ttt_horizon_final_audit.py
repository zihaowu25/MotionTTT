"""CPU-only integrity/count audit and reporting corrections for a sealed run.

Never imports a backbone, loads labels/fast weights, changes predictions, or
rewrites the sealed protocol/source/summary.  Partial runs never receive a pass.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'assets/runs/ttt_horizon_v1'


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
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False) + '\n')
    tmp.replace(path)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def successful(row):
    return bool(row.get('successful_update', not row.get('failure') and
                       ('loss' in row or 'support_loss' in row)))


def audit(run, allow_incomplete=False):
    run = Path(run).resolve()
    panel_path, protocol_path, summary_path = (
        run / 'panel.json', run / 'protocol.json', run / 'summary.json')
    panel, protocol, summary = map(read, (panel_path, protocol_path, summary_path))
    execution = read(run / 'execution_complete.json') if (
        run / 'execution_complete.json').exists() else {}
    final_results = bool(execution.get('complete') and summary.get('complete'))
    if not final_results and not allow_incomplete:
        raise ValueError('Run is not final; use --allow-incomplete for a non-passing partial audit')
    issues, counts, artifact_records, source_checks = [], [], [], {}

    def check(condition, code, **detail):
        if not condition:
            issues.append(dict(code=code, **detail))
        return bool(condition)

    check(protocol['panel_sha256'] == sha(panel_path), 'panel_sha_mismatch')
    check(summary['panel_sha256'] == sha(panel_path), 'summary_panel_sha_mismatch')
    for name, expected in protocol.get('source_files', {}).items():
        path = ROOT / name
        actual = sha(path) if path.exists() else None
        source_checks[name] = dict(expected=expected, actual=actual)
        check(actual == expected, 'sealed_source_sha_mismatch', path=str(path))
    for backbone, record in protocol.get('formal_weights', {}).items():
        for path_key, sha_key in [('path', 'sha256'), ('receipt', 'receipt_sha256')]:
            path = Path(record[path_key])
            check(path.exists() and sha(path) == record[sha_key],
                  'formal_weight_binding_mismatch', backbone=backbone, path=str(path))

    model_targets = {}
    for backbone in ['duomo', 'genmo']:
        model = summary['models'][backbone]
        target = int(model.get('last_common_k', -1))
        model_targets[backbone] = target
        if final_results:
            check(target >= protocol.get('first_horizon', 100),
                  'final_run_did_not_finish_mandatory_horizon', backbone=backbone)
        for case in panel['cases']:
            name = case['name']
            folder = run / 'predictions' / backbone / name
            case_file = run / 'cases' / (name + '.json')
            if not check(case_file.exists(), 'case_file_missing', backbone=backbone, case=name):
                continue
            case_sha = sha(case_file)
            check(read(case_file) == case, 'case_differs_from_panel', backbone=backbone, case=name)
            trace_path = folder / 'trace.json'
            trace = read(trace_path).get('rows', []) if trace_path.exists() else []
            failed_rows = [r for r in trace if r.get('failure')]
            first_failed_step = min((int(r['step']) for r in failed_rows), default=None)
            binding_path = folder / 'binding.json'
            binding = read(binding_path) if binding_path.exists() else None
            binding_sha = digest(binding) if binding is not None else None
            if binding is not None:
                check(binding.get('case') == case, 'worker_binding_case_mismatch',
                      backbone=backbone, case=name)
                if backbone in protocol.get('formal_weights', {}):
                    checkpoint = binding.get('checkpoint', {})
                    check(checkpoint.get('sha256', checkpoint.get('sha')) ==
                          protocol['formal_weights'][backbone]['sha256'],
                          'worker_basis_differs_from_protocol', backbone=backbone, case=name)
            existing = {int(p.stem[1:]) for p in folder.glob('k*.json')
                        if p.stem[1:].isdigit()}
            expected = set(range(0, target + 1, 10)) if target >= 0 else set()
            for k in sorted(expected - existing):
                check(False, 'expected_checkpoint_missing', backbone=backbone, case=name, K=k)
            base = None
            if (folder / 'k00.npz').exists():
                try:
                    with np.load(folder / 'k00.npz', allow_pickle=False) as z:
                        base = {key: z[key].copy() for key in
                                ['root_world', 'frame_ids', 'timestamps', 'K', 'T_camera_from_world']}
                except Exception as exc:
                    check(False, 'baseline_geometry_unreadable', backbone=backbone, case=name, error=repr(exc))
            first_fallback_k = None
            for k in sorted(existing):
                sidecar = folder / f'k{k:02d}.json'
                npz = sidecar.with_suffix('.npz')
                metric_file = run / 'evaluation' / backbone / name / f'k{k:02d}.json'
                try:
                    record = read(sidecar)
                    actual = record.get('actual_updates')
                    status = record.get('status')
                    fallback = status != 'ready'
                    if fallback and first_fallback_k is None:
                        first_fallback_k = k
                    context = dict(backbone=backbone, case=name, K=k)
                    check(record.get('complete') is True, 'prediction_not_complete', **context)
                    check(record.get('step') == k, 'prediction_step_mismatch', **context)
                    check(record.get('binding_sha256') == binding_sha,
                          'prediction_binding_sha_mismatch', **context)
                    check(record.get('labels_read_online') is False,
                          'online_label_boundary_failed', **context)
                    check(isinstance(actual, int) and 0 <= actual <= k,
                          'actual_updates_invalid', actual_updates=actual, **context)
                    trace_actual = sum(successful(r) for r in trace if r.get('step', 0) <= k)
                    check(actual == trace_actual, 'actual_updates_trace_mismatch',
                          actual_updates=actual, trace_updates=trace_actual, **context)
                    if not fallback:
                        check(actual == k, 'ready_checkpoint_has_fewer_actual_updates', **context)
                    else:
                        check(bool(record.get('fallback_reason') or record.get('failure')),
                              'fallback_reason_missing', **context)
                    actual_sha = sha(npz) if npz.exists() else None
                    check(actual_sha == record.get('prediction_sha256'),
                          'prediction_npz_sha_mismatch', **context)
                    root_exact = False
                    if npz.exists() and base is not None:
                        with np.load(npz, allow_pickle=False) as z:
                            check(np.isfinite(z['vertices_world']).all() and
                                  np.isfinite(z['root_world']).all(),
                                  'nonfinite_generated_geometry', **context)
                            root_exact = np.array_equal(z['root_world'], base['root_world'])
                            check(root_exact and record.get('root_exact') is True,
                                  'root_changed_from_k0', **context)
                            for key in ['frame_ids', 'timestamps', 'K', 'T_camera_from_world']:
                                check(np.array_equal(z[key], base[key]),
                                      'time_camera_changed_from_k0', field=key, **context)
                    metric_sha = None
                    if metric_file.exists():
                        metric = read(metric_file)
                        metric_sha = sha(metric_file)
                        check(metric.get('status') == 'ready', 'metric_not_ready', **context)
                        check(metric.get('case_sha256') == case_sha,
                              'metric_case_sha_mismatch', **context)
                        check(metric.get('prediction_sha256') == actual_sha,
                              'metric_prediction_sha_mismatch', **context)
                        check(metric.get('prediction_receipt_sha256') == sha(sidecar),
                              'metric_prediction_receipt_sha_mismatch', **context)
                        expected_evaluator_sha = protocol['source_files'].get('scripts/ttt_horizon_evaluate.py')
                        check(metric.get('evaluator_sha256') == expected_evaluator_sha,
                              'metric_evaluator_sha_mismatch', **context)
                        check(metric.get('backbone') == backbone and metric.get('step') == k
                              and metric.get('case') == name, 'metric_identity_mismatch', **context)
                        check(metric.get('prediction_status') == status,
                              'metric_prediction_status_mismatch', **context)
                        check(metric.get('fast_weights_read') is False and
                              metric.get('labels_read_only_in_this_post_seal_process') is True,
                              'evaluation_label_boundary_failed', **context)
                        check(all(v is None or finite(v) for v in metric['metrics'].values()),
                              'metric_nonfinite_without_na', **context)
                    elif k in expected:
                        check(False, 'expected_metric_missing', **context)
                    counts.append(dict(**context, dataset=case['dataset'],
                        in_fixed_common_panel=k <= target,
                        nominal_K=k, actual_updates=actual,
                        trace_successful_updates=trace_actual,
                        first_failure_trace_step=first_failed_step,
                        first_fallback_checkpoint=first_fallback_k,
                        prediction_status=status,
                        failure=record.get('failure') or record.get('fallback_reason'),
                        root_exact=root_exact,
                        metric_available=metric_file.exists()))
                    artifact_records.append(dict(**context, prediction_sha256=actual_sha,
                        prediction_receipt_sha256=sha(sidecar), case_sha256=case_sha,
                        metric_sha256=metric_sha))
                except Exception as exc:
                    check(False, 'artifact_read_or_validation_error', backbone=backbone,
                          case=name, K=k, error=repr(exc))
            # State the first fallback consistently also on earlier K rows.
            for item in counts:
                if item['backbone'] == backbone and item['case'] == name:
                    item['first_fallback_checkpoint'] = first_fallback_k

    original_summary_sha = sha(summary_path)
    corrected = copy.deepcopy(summary)
    overrides = []
    for backbone, model in corrected['models'].items():
        for dataset, domain in model['domains'].items():
            names = [c['name'] for c in panel['cases'] if c['dataset'] == dataset]
            for row in domain['rows']:
                k = row['K']
                trace_metrics = row['trace']
                changes = {}
                if k == 0:
                    trace_metrics['mean_support_loss'] = None
                    changes['mean_support_loss'] = None
                generation_times, missing = [], []
                for name in names:
                    sidecar = run / 'predictions' / backbone / name / f'k{k:02d}.json'
                    seconds = read(sidecar).get('seconds') if sidecar.exists() else None
                    generation_times.append(seconds)
                    if not finite(seconds):
                        missing.append(name)
                generation_sum = sum(generation_times) if not missing else None
                generation_mean = generation_sum / len(names) if generation_sum is not None else None
                trace_metrics['generation_seconds_sum'] = generation_sum
                trace_metrics['mean_generation_seconds'] = generation_mean
                changes.update(generation_seconds_sum=generation_sum,
                               mean_generation_seconds=generation_mean,
                               generation_seconds_missing_cases=missing)
                selected = [r for r in counts if r['backbone'] == backbone and
                            r['dataset'] == dataset and r['K'] == k]
                observed_updates = [r['actual_updates'] for r in selected]
                counts_complete = len(selected) == len(names) and all(isinstance(v, int) for v in observed_updates)
                actual_summary = dict(case_count=len(names), audited_case_count=len(selected),
                    min_actual_updates=min(observed_updates) if counts_complete else None,
                    max_actual_updates=max(observed_updates) if counts_complete else None,
                    successful_update_total=sum(observed_updates) if counts_complete else None,
                    reached_nominal_k_count=sum(v == k for v in observed_updates) if counts_complete else None)
                row['actual_update_counts'] = actual_summary
                row['support_loss_measurement'] = 'NA at K0; for K>0, loss recorded before the Kth attempted update, not recomputed at W_K'
                overrides.append(dict(backbone=backbone, dataset=dataset, K=k,
                    trace_overrides=changes, actual_update_counts=actual_summary,
                    support_loss_measurement=row['support_loss_measurement']))
    corrected['reporting_postprocess'] = dict(original_summary_sha256=original_summary_sha,
        audit_script_sha256=sha(__file__), scores_and_stop_decisions_unchanged=True,
        bootstrap_and_denominators_unchanged=True)
    write(run / 'summary_postprocessed.json', corrected)
    write(run / 'report_overrides.json', dict(schema='ttt_horizon_report_overrides_v1',
        original_summary_sha256=original_summary_sha, rows=overrides,
        corrections_only=True, scores_and_stop_decisions_unchanged=True))
    csv_path = run / 'case_update_counts.csv'
    tmp = csv_path.with_name(csv_path.name + '.partial')
    with tmp.open('w', newline='') as stream:
        columns = ['backbone', 'case', 'dataset', 'K', 'nominal_K', 'actual_updates',
            'trace_successful_updates', 'first_failure_trace_step',
            'first_fallback_checkpoint', 'prediction_status', 'failure',
            'in_fixed_common_panel', 'root_exact', 'metric_available']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(counts)
    tmp.replace(csv_path)
    check(sha(summary_path) == original_summary_sha, 'sealed_summary_was_modified')
    result = dict(schema='ttt_horizon_final_audit_v1', complete=final_results,
        passed=not issues if final_results else None,
        status='passed' if final_results and not issues else 'failed' if final_results else 'partial_not_accepted',
        scope='CPU artifact SHA, counts and frozen-root audit; visual acceptance is separate',
        gpu_used=False, labels_loaded=False, fast_weights_loaded=False,
        model_last_common_k=model_targets, cases_per_model=len(panel['cases']),
        checkpoints_audited=len(artifact_records), issues=issues,
        source_checks=source_checks, artifacts=artifact_records,
        panel_sha256=sha(panel_path), protocol_sha256=sha(protocol_path),
        original_summary_sha256=original_summary_sha,
        audit_script_sha256=sha(__file__), generated_unix=time.time(),
        original_summary_preserved=True,
        reporting_outputs=['summary_postprocessed.json', 'report_overrides.json', 'case_update_counts.csv'],
        reporting_output_sha256={name: sha(run / name) for name in
            ['summary_postprocessed.json', 'report_overrides.json', 'case_update_counts.csv']})
    write(run / 'final_audit.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    result = audit(args.run, args.allow_incomplete)
    print(json.dumps({k: result[k] for k in
        ['complete', 'passed', 'status', 'checkpoints_audited', 'issues']}, indent=2))
    if result['passed'] is False:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
