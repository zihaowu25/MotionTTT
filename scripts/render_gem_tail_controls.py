"""Same-frame paired visual audit for the sealed short GENMO controls."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import gem_tail_controls as trial
import render_gem_ttt_diagnosis as renderer


def selection():
    p = trial.bound_plan()
    methods = ['g0', 'coverage_visible_final', *trial.CONFIGS]
    aliases = dict(zip(['GT', *methods],
                       ['GT', 'G0', 'Meta B', 'Fixed B', 'Meta lambda .3', 'Meta half LR', 'Meta cap W']))
    result = dict(ids=p['visual_ids'], methods=methods, aliases=aliases,
                  method_roots={'coverage_visible_final': str(trial.OLD)},
                  plan_sha=trial.rt.sha(trial.OUT / 'plan.json'),
                  summary_sha=trial.rt.sha(trial.OUT / 'summary.json'),
                  wrapper_sha=trial.rt.sha(Path(__file__)),
                  renderer_sha=trial.rt.sha(ROOT / 'scripts/render_gem_ttt_diagnosis.py'),
                  fixed_before_results=True,
                  selection='Same four v4 SHA-selected representatives and the previously known worst case')
    trial.rt.write(trial.OUT / 'visual/selection.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    renderer.OUT = trial.OUT
    renderer.selection = selection
    renderer.run(args.rank, args.workers)
