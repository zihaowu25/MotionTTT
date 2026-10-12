"""Prediction-side bank reader; no label manifests or body-label loaders."""
import json
from pathlib import Path
import torch
from motionttt.runtime import sha256_file
from motionttt.paths import rebase_dataset_references
from motionttt.data.episode_bank import load_episode_bank

def load_inputs(row,device='cuda'):
    row=rebase_dataset_references(row)
    assert sha256_file(row['bank'])==row['bank_sha256']
    assert sha256_file(row['cache'])==row['cache_sha256']
    episode,_=load_episode_bank(row['bank'],device)
    state=torch.load(row['cache'],map_location=device,weights_only=True)
    assert state['contains_labels'] is False and state['bank_sha256']==row['bank_sha256']
    assert episode.labels is None
    return episode,state['caches']

def save_prediction(path,prediction,targets,metadata):
    import numpy as np
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays={k:getattr(prediction,k).detach().cpu().numpy() for k in ('centered_mesh','root_step','root_world','mesh_world')}
    arrays.update(frame_ids=targets.frame_ids.cpu().numpy(),timestamps=targets.timestamps.cpu().numpy(),
                  metadata_json=np.asarray(json.dumps(metadata,sort_keys=True,allow_nan=False)))
    with path.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    path.with_suffix('.partial').replace(path)
