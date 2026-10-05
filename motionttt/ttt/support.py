"""Select matched supports from permitted 2D visibility, without hidden labels."""
import torch

def missing_limb_and_duration(observations,visible,parts):
    choices=[]
    for part_id in (2,3,4,5):
        points=parts==part_id
        if not points.any():
            continue
        fraction=visible[:,points].float().mean(-1)
        choices.append((float((1-fraction)[observations.frame_valid].mean()),part_id,fraction))
    if not choices:
        raise ValueError('No declared limb topology')
    # Tie break on part ID, never on GT/body reconstruction errors.
    _,part_id,fraction=max(choices,key=lambda x:(x[0],-x[1]))
    dt=float(torch.median(observations.timestamps[1:]-observations.timestamps[:-1]))
    missing=((fraction<.5)&observations.frame_valid).cpu().tolist()
    runs=[];current=0
    for absent in missing+[False]:
        if absent:current+=1
        elif current:runs.append(current*dt);current=0
    duration=float(torch.tensor(runs).median()) if runs else 1.
    durations=[max(.25,min(2.,duration/2)),max(.25,min(2.,duration))]
    return part_id,durations,{'selected_part_id':part_id,'missing_run_seconds':runs,'duration_seconds':duration,
                              'selection_inputs':'permitted visibility and timestamps only'}
