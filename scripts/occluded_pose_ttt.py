"""Finite occluded-pose TTT workflow. Debug never launches formal experiments."""
import argparse
import sys
import os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['plan','prepare','index','contacts','invariants','train','infer','evaluate'])
    parser.add_argument('--debug',action='store_true')
    parser.add_argument('--run-id',help='Separate immutable preparation/run directory, e.g. formal_v1')
    parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--name',choices=['similarity_historical','translation_historical','full2d_historical','similarity_varied','translation_varied','full2d_varied','static_varied','static_historical'],default='similarity_varied')
    parser.add_argument('--seed',type=int,default=11);parser.add_argument('--presentations',type=int,default=1024)
    parser.add_argument('--checkpoint',type=Path)
    x = parser.parse_args()
    if x.run_id:os.environ['MOTIONTTT_POSE_RUN'] = x.run_id
    if x.workers < 1 or not 0 <= x.rank < x.workers: parser.error('Invalid worker shard')
    if x.stage in ('plan','prepare','index'):
        from motionttt.pose_recovery.preparation import plan,worker,index
        if x.stage=='plan':plan(x.debug)
        elif x.stage=='prepare':worker(x.rank,x.workers)
        else:index()
    elif x.stage in ('contacts','invariants'):
        from motionttt.pose_recovery.debug import contacts,invariants
        contacts() if x.stage=='contacts' else invariants()
    elif x.stage=='train':
        from motionttt.pose_recovery.training import train
        train(x.name,x.seed,x.presentations,x.debug)
    else:
        if x.checkpoint is None:parser.error('--checkpoint required')
        if x.stage=='infer':
            # Debug guard: a real prediction must run with the body-label loader disabled.
            import motionttt.data.clip_dataset as clips
            def forbidden(*args,**kwargs):raise RuntimeError('Body-label access forbidden during inference')
            clips.load_motion_labels = forbidden
            from motionttt.pose_recovery.inference import inference
            inference(x.checkpoint,x.rank,x.workers)
        else:
            from motionttt.pose_recovery.evaluation import evaluate
            evaluate(x.checkpoint)


if __name__=='__main__':main()
