"""Finite GENMO/GEM preparation, adaptation, training and evaluation commands."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['plan','prepare','debug','calibrate','train','infer','evaluate','summarize','visualize','seal'])
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=11)
    p.add_argument('--model',default='fixed');p.add_argument('--steps',type=int,default=3)
    p.add_argument('--updates',type=int,default=1024);p.add_argument('--id')
    p.add_argument('--distributed-meta',action='store_true')
    args=p.parse_args()
    if args.stage=='plan':
        from motionttt.experiments.gem.preparation import plan
        plan()
    elif args.stage=='prepare':
        from motionttt.experiments.gem.preparation import worker
        worker(args.rank,args.workers,args.limit,[args.id] if args.id else None)
    elif args.stage=='debug':
        from motionttt.experiments.gem.debug import run
        run(args.id)
    else:
        from motionttt.experiments.gem.execution import dispatch
        dispatch(args)


if __name__=='__main__':main()
