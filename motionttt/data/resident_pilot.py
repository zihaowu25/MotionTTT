"""Verified resident frozen episodes; offline labels stay outside inference banks."""
import dataclasses, json
from pathlib import Path
from motionttt.runtime import sha256_file
from motionttt.data.clip_dataset import ClipDataset
from motionttt.data.episode_bank import load_episode_bank

def resident_bank(manifest, index, split, device, load_labels):
    dataset = ClipDataset(manifest, split=split, load_labels=load_labels)
    rows = {r['clip_id']: i for i, r in enumerate(dataset.rows)}
    records = json.loads(Path(index).read_text())
    loaded = []
    for record in records:
        if record['clip_id'] not in rows:
            continue
        if split == 'train' and record.get('adaptation_eligible') is False:
            continue
        if split == 'train' and record['metadata'].get('protocol_version') != 'local_recovery_v2' and record['deployment_seconds'] != .5:
            continue
        if sha256_file(record['path']) != record['sha256']:
            raise ValueError('Episode bank checksum changed')
        obs, labels, row = dataset[rows[record['clip_id']]]
        episode, metadata = load_episode_bank(record['path'], device, record['metadata'])
        if metadata['observations_sha256'] != row['observations_sha256']:
            raise ValueError('Observation and episode bank versions disagree')
        if metadata['clip_id'] != obs.clip_id or episode.targets.uv.shape != obs.uv.shape:
            raise ValueError('Episode identity or dimensions disagree')
        if load_labels:
            if not row.get('training_ready'):
                raise ValueError('Resident training requires reviewed data')
            episode = dataclasses.replace(episode, labels=labels.to(device))
            episode.validate()
        else:
            assert episode.labels is None
        loaded.append((episode, obs.to(device), row, record))
    if not loaded:
        raise ValueError('No verified episodes')
    return loaded
