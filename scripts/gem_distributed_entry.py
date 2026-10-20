"""Narrow torchrun entry for same-video two-support meta differentiation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
command=sys.argv[1]
if command=='check':
    from motionttt.experiments.gem.distributed_debug import run
    run()
elif command.startswith('train:'):
    from motionttt.experiments.gem.training import train
    _,seed,steps=command.split(':');train(int(seed),int(steps),distributed_meta=True)
elif command.startswith('train_debug:'):
    from motionttt.experiments.gem.training import train
    _,seed,steps=command.split(':');train(int(seed),int(steps),debug=True,distributed_meta=True)
elif command=='reject_resume_mismatch':
    from motionttt.experiments.gem.training import train
    from motionttt.experiments.gem.runtime import OUT,write
    import torch.distributed as dist
    import os
    try:train(997,2,debug=True,distributed_meta=True)
    except ValueError as exc:
        if 'Resume identity differs' not in str(exc):raise
        if int(os.environ['LOCAL_RANK'])==0:
            write(OUT/'debug/resume_mismatch_acceptance.json',dict(passed=True,reason=str(exc)))
    else:raise AssertionError('Mismatched target-update configuration was accepted')
    finally:
        if dist.is_initialized():dist.destroy_process_group()
else:raise ValueError('Unknown distributed entry')
