"""Read-only milestone stream; never launches, retries or terminates workloads."""
import json,time
from pathlib import Path
OUT=Path('/kling_test/gen4/wuzihao08/MotionTTT/assets/runs/paper_evaluation_genmo1024_20261101_v1')
def read(p):return json.loads(p.read_text())
previous=None
while True:
    states={p.parent.name:read(p) for p in (OUT/'training').glob('*/status.json')}
    updates={k:v.get('updates',128) for k,v in states.items()}
    progress=sum(max(0,v-128) for v in updates.values())
    proofs=len(list((OUT/'training').glob('*/migration_probe.json')))
    stages={p.parent.name:read(p).get('stage') for p in (OUT/'pipeline').glob('*/status.json')}
    score_workers=[read(p) for p in (OUT/'score_workers').glob('*.json')]
    scored=sum(x.get('done',0) for x in score_workers)
    devices=[x for p in (OUT/'resources').glob('*/status.json') for x in read(p)['devices']]
    full_hour=bool(devices) and all(x['full_hour_observed'] for x in devices)
    failures=[dict(path=str(p),data=read(p)) for p in list((OUT/'queue').glob('FAILED_*.json'))+list((OUT/'pipeline').glob('*/error.json'))]
    media=(OUT/'visual_audit/exports_ready.json').exists()
    key=(proofs,progress//64,scored//256,tuple(sorted(stages.items())),bool(failures),full_hour,media)
    if key!=previous:
        seconds=[v['seconds'] for v in states.values() if 'seconds' in v]
        print(json.dumps(dict(time=time.time(),migration_probes=proofs,effective_update_counts=updates,
            continued_updates=progress,target_continued_updates=12*896,stages=stages,scored=scored,
            mean_latest_update_seconds=sum(seconds)/len(seconds) if seconds else None,
            full_hour_observed_on_all_16=full_hour,
            min_hour_gpu_util=min((x['hour_gpu_util'] for x in devices),default=None),
            min_hour_memory_percent=min((x['hour_memory_percent'] for x in devices),default=None),
            failures=failures,visual_exports_ready=media,actual_visual_review_pending=media)),flush=True)
        previous=key
    if failures:raise SystemExit(1)
    if media:break
    time.sleep(30)
