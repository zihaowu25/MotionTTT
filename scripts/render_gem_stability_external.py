"""Reuse the project EMDB renderer with the locked two-by-two TTT methods."""
import argparse,inspect,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_stability_external as exp
from motionttt.experiments.gem import external_visual as visual


def link_reference():
    p=exp.bound()
    for job in p['jobs']:
        source=exp.old.EXTERNAL/'predictions'/job['track']/'g0'/job['id']
        dest=exp.OUT/'predictions'/job['track']/'g0'/job['id'];dest.mkdir(parents=True,exist_ok=True)
        for n in ['body.npz','receipt.json']:
            original=source/n;target=dest/n
            if original.exists():
                if not target.exists():os.link(original,target)
                assert exp.rt.sha(original)==exp.rt.sha(target)
        original=exp.old.EXTERNAL/'evaluation'/job['track']/'g0'/(job['id']+'.json')
        target=exp.OUT/'evaluation'/job['track']/'g0'/(job['id']+'.json');target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():os.link(original,target)
    exp.rt.write(exp.OUT/'visual_renderer_binding.json',dict(renderer_sha=exp.rt.sha(visual.__file__),
        wrapper_sha=exp.rt.sha(__file__),methods=['g0',*exp.trial.CONFIGS],reference_hardlinks=True,
        external_plan_sha=exp.rt.sha(exp.OUT/'plan.json'),window_scope='First/middle/last120 frame windows; display cuts only; not whole long-video visual inspection'))


def run(rank,workers):
    exp.bound();source=inspect.getsource(visual.result_media)
    old="methods=['g0','fixed','meta11','meta29','meta47']"
    assert source.count(old)==1
    source=source.replace(old,"methods=['g0','fixed_visible','fixed_capw','meta_visible','meta_capw']")
    source=source.replace("for m in methods[2:]", "for m in methods[1:]")
    source=source.replace("2 source-SHA representatives per track, plus 2 largest signed whole-sequence changes across all Meta seeds", "2 source-SHA representatives per track, plus 2 largest signed whole-sequence changes across all four locked candidates")
    scope=dict(visual.__dict__);scope['EXTERNAL']=exp.OUT
    exec(compile(source,visual.__file__,'exec'),scope)
    scope['result_media'](rank,workers)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','render']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.stage=='plan':link_reference()
    else:run(a.rank,a.workers)
