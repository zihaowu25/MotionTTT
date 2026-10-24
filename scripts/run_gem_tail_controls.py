"""Finite 8-GPU executor; no scheduler or background retry loop."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/runs/gem_tail_controls_v1'
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import gem_tail_controls as trial


def run_stage(stage, jobs):
    processes = []
    for index, (name, rank, workers) in enumerate(jobs):
        gpu = index if stage != 'render' else index
        assert gpu < 8
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        if stage == 'render':
            command = [sys.executable, str(ROOT / 'scripts/render_gem_tail_controls.py'),
                       '--rank', str(rank), '--workers', str(workers)]
        else:
            command = [sys.executable, str(ROOT / 'scripts/gem_tail_controls.py'),
                       stage, '--name', name, '--rank', str(rank), '--workers', str(workers)]
        log = OUT / 'logs' / f'{stage}_{name}_{rank}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        processes.append((name, rank, process, log))
    failed = []
    for name, rank, process, log in processes:
        code = process.wait()
        trial.rt.write(OUT / 'processes' / f'{stage}_{name}_{rank}.json',
                       dict(exit_code=code, pid=process.pid, log=str(log), stage=stage))
        print(stage, name, rank, 'exit', code, flush=True)
        if code:
            failed.append((name, rank, code, str(log)))
    if failed:
        raise RuntimeError(f'{stage} failed: {failed}')


def verify_stage(stage):
    p = trial.bound_plan()
    for name in trial.CONFIGS:
        folder = OUT / stage / name
        files = list(folder.glob('*.json'))
        if len(files) != len(p['evaluation_ids']):
            raise RuntimeError(f'{stage} incomplete for {name}: {len(files)}')
        records = [trial.read(x) for x in files]
        assert {r['id'] for r in records} == set(p['evaluation_ids'])
        assert all(r['status'] == 'complete' for r in records)
        if stage == 'inference':
            assert all(r['labels_read'] is False for r in records)
            for r in records:
                pred = OUT / 'predictions' / name / r['id'] / 'body.npz'
                assert trial.rt.sha(pred) == r['prediction']['prediction_sha256']
    trial.rt.write(OUT / f'{stage}_verified.json',
                   dict(complete=True, plan_sha=trial.rt.sha(OUT / 'plan.json'),
                        conditions=len(p['evaluation_ids']), configurations=len(trial.CONFIGS)))


def main():
    trial.rt.verify_seal()
    p = trial.bound_plan()
    assert trial.read(OUT / 'smoke.json')['zero_step_equal']
    start = time.monotonic()
    trial.rt.write(OUT / 'execution_status.json',
                   dict(stage='inference', complete=False, plan_sha=trial.rt.sha(OUT / 'plan.json')))
    jobs = [(name, rank, 2) for name in trial.CONFIGS for rank in range(2)]
    if not (OUT / 'inference_verified.json').exists():
        run_stage('infer', jobs)
        verify_stage('inference')
    trial.rt.write(OUT / 'execution_status.json', dict(stage='evaluation', complete=False))
    if not (OUT / 'evaluation_verified.json').exists():
        run_stage('evaluate', jobs)
        verify_stage('evaluation')
    trial.summarize()
    trial.rt.write(OUT / 'execution_status.json', dict(stage='render', complete=False))
    visual_ids = p['visual_ids']
    if not (OUT / 'render_verified.json').exists():
        run_stage('render', [('visual', rank, len(visual_ids)) for rank in range(len(visual_ids))])
        manifests = [trial.read(OUT / 'visual' / ident / 'manifest.json') for ident in visual_ids]
        assert len(manifests) == len(visual_ids)
        for manifest in manifests:
            assert manifest['frames'] == 120 and len(manifest['predictions']) == 6
            for path, sha in manifest['media'].items():
                assert trial.rt.sha(path) == sha
        trial.rt.write(OUT / 'render_verified.json', dict(complete=True, cases=len(manifests)))
    trial.rt.write(OUT / 'execution_status.json',
                   dict(stage='awaiting_actual_visual_review', complete=False,
                        elapsed_hours=(time.monotonic() - start) / 3600,
                        plan_sha=trial.rt.sha(OUT / 'plan.json')))


if __name__ == '__main__':
    main()
