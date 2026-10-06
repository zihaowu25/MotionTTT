"""Finite MotionTTT expansion stages; never schedules recurring execution."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.expansion.common import *
from motionttt.expansion.prepare import plan,worker
from motionttt.expansion.experiment import calibrate,summarize_calibration,predict_worker
p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','prepare','calibrate','calibration-summary','predict']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--split',default='all');p.add_argument('--stage',default='E2_train');p.add_argument('--limit',type=int);p.add_argument('--key');p.add_argument('--track');x=p.parse_args()
if x.mode=='plan':plan()
elif x.mode=='prepare':worker(x.rank,x.workers,x.split,x.limit,[x.key] if x.key else None,[x.track] if x.track else None)
elif x.mode=='calibrate':calibrate(x.rank,x.workers)
elif x.mode=='calibration-summary':summarize_calibration()
elif x.mode=='predict':predict_worker(x.stage,x.rank,x.workers,x.limit)
