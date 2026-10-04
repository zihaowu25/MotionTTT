"""Fail closed on missing, changed, unpaired, or non-finite diagnostic artifacts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import torch
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import diagnose_recovery_updates as d


def finite_json(value):
    if isinstance(value, float):
        assert math.isfinite(value), 'Non-finite JSON metric'
    elif isinstance(value, dict):
        for item in value.values(): finite_json(item)
    elif isinstance(value, list):
        for item in value: finite_json(item)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b


def verify_npz(path):
    with np.load(path) as data:
        assert all(np.isfinite(data[k]).all() for k in data.files), str(path)
    return str(path)


def main():
    torch.set_num_threads(2)
    out = d.OUT
    plan = json.loads((out/'plan.json').read_text())
    assert d.sha256_file(d.CKPT) == plan['checkpoint_sha256']
    assert d.sha256_file(d.CONFIG) == plan['config_sha256']
    assert d.sha256_file(d.DATA/'manifests/clips.jsonl') == plan['manifest_sha256']
    assert d.sha256_file(d.INDEX) == plan['bank_index_sha256']
    counts = {}
    for path, pattern, expected in [('cases','*/diagnostics.json',56),('controlled/cases','*/diagnostics.json',64),
                                    ('capacity','*_H1.json',16),('observation_targets','*_H1.json',48),
                                    ('controlled/normmatched','*_D*.json',16)]:
        records = [json.loads(p.read_text()) for p in (out/path).glob(pattern)]
        assert len(records) == expected, (path, len(records), expected)
        for record in records:
            finite_json(record)
            assert record.get('status','complete') == 'complete'
            assert record.get('split','validation') in ['train','validation']
        counts[path] = len(records)
    for path in ['cases','controlled/cases']:
        for p in (out/path).glob('*/diagnostics.json'):
            record = json.loads(p.read_text())
            assert record['checkpoint_sha256'] == plan['checkpoint_sha256']
            assert set(record['variants']) == set(v['name'] for v in plan['variants'])
            for name, variant in record['variants'].items():
                expected_steps = 10 if name == 'self_10steps' else 3
                assert len(variant['trace']) == expected_steps and variant['failure'] is None
                assert all(step['metrics']['max_root_change_mm'] == 0 for step in variant['trace'])
    exits = list(out.rglob('*exit_code*.json'))
    assert len(exits) == 7
    for p in exits:
        records = json.loads(p.read_text())
        if isinstance(records, dict): records = [records]
        assert all(r['exit_code'] == 0 for r in records), str(p)
    control = json.loads((out/'controlled/plan.json').read_text())
    grouped = {}
    for job in control['jobs']:
        assert job['split'] == 'validation'
        assert d.sha256_file(job['path']) == job['sha256']
        grouped.setdefault(job['condition_id'], []).append(job)
    for ident, jobs in grouped.items():
        assert len(jobs) == 4
        states = [torch.load(j['path'], map_location='cpu', weights_only=True) for j in jobs]
        for state in states:
            assert state['contains_labels'] is False
            for key in ['final','query','targets','O','H','V']:
                assert equal(state[key], states[0][key]), (ident, key)
    npzs = list((out/'cases').glob('*/*.npz')) + list((out/'controlled/cases').glob('*/*.npz'))
    assert len(npzs) == (56+64)*11
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(verify_npz, npzs))
    scripts = sorted((ROOT/'scripts').glob('*recovery*diagnostic*.py'))
    names = ['diagnose_recovery_updates.py','diagnose_update_capacity.py','diagnose_observation_targets.py',
             'diagnose_support_transfer.py','prepare_diagnostic_occlusions.py','summarize_recovery_diagnostics.py',
             'analyze_recovery_bottlenecks.py','visualize_diagnostic_occlusions.py',
             'visualize_recovery_diagnostics.py','visualize_support_transfer.py','verify_recovery_diagnostics.py']
    report = {'status':'passed','counts':counts,'finite_prediction_files':len(npzs), 'paired_conditions':len(grouped),
              'exit_receipts_all_zero':True,'labels_absent_in_controlled_banks':True,
              'final_query_targets_O_H_V_identical_within_control':True,'original_asset_hashes_unchanged':True,
              'checkpoint_sha256':plan['checkpoint_sha256'],'config_sha256':plan['config_sha256'],
              'manifest_sha256':plan['manifest_sha256'],'original_source_commit':plan['source_commit'],
              'current_script_sha256':{n:d.sha256_file(ROOT/'scripts'/n) for n in names},
              'phase1_source_snapshots':{p.name:d.sha256_file(p) for p in (out/'source_phase1').glob('*.py')},
              'test_split_used_in_experiments':False,
              'scope':'Artifact and pairing audit; visual review recorded separately. Data manifest read only for sample selection.'}
    d.write(out/'integrity_review.json',report)
    print(json.dumps({k:report[k] for k in ['status','counts','finite_prediction_files','paired_conditions']},indent=2))


if __name__ == '__main__':
    main()
