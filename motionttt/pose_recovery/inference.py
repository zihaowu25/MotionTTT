"""Label-free fixed-final-step inference and shared frozen body conversion."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from .runtime import ROOT, OUT, gate, rows, adapter, write
from .engine import predict
from motionttt.ttt.inputs import load_inputs, save_prediction
from motionttt.runtime import sha256_file


def inference(checkpoint, rank=0, workers=1):
    gate(); checkpoint = Path(checkpoint)
    receipt = json.loads((checkpoint.parent / 'receipt.json').read_text())
    if not receipt['complete'] or receipt['checkpoint_sha256'] != sha256_file(checkpoint):
        raise ValueError('Checkpoint is not complete/bound')
    a = adapter(); state = torch.load(checkpoint, map_location='cuda', weights_only=True)
    cfg = state['config']
    if state['binding']['plan_sha256'] != sha256_file(OUT / 'plan.json') or state['binding']['index_sha256'] != sha256_file(OUT / 'episode_index.json'):
        raise ValueError('Inference input/source binding mismatch')
    a.basis = state['basis']; static = state['static'] if cfg['training_mode'] == 'static' else None
    from motionttt.backbones.body_export import BodyExporter
    exporter = BodyExporter(a.provider.upstream_root, ROOT / 'assets')
    for row in rows(None, False)[rank::workers]:
        dest = OUT / 'predictions' / checkpoint.parent.name / row['job']['id']; dest.mkdir(parents=True, exist_ok=True)
        if (dest / 'receipt.json').exists():
            old = json.loads((dest / 'receipt.json').read_text())
            if old['checkpoint_sha256'] != receipt['checkpoint_sha256'] or old['bank_sha256'] != row.get('bank_sha256'):
                raise ValueError('Prediction resume mismatch')
            if not all(sha256_file(dest / (k+'.npz')) == v['sha256'] and sha256_file(dest / (k+'_body.npz')) == v['body_sha256'] for k,v in old.get('variants',{}).items()):
                raise ValueError('Prediction checksum mismatch')
            continue
        common = dict(complete=True, labels_read=False, checkpoint_sha256=receipt['checkpoint_sha256'], bank_sha256=row.get('bank_sha256'),
                      plan_sha256=sha256_file(OUT / 'plan.json'), config=cfg, debug_only=receipt['debug_only'])
        if row['status'] == 'input_failure':
            write(dest / 'receipt.json', dict(common, input_unavailable=True, reason=row['reason'], variants={}))
            continue
        ep, cache = load_inputs(row)
        base, result, record = predict(a, cache, ep, cfg, static)
        variants = {}
        for name, pred in [('B0',base), ('TTT' if static is None else 'static',result)]:
            path = dest / (name+'.npz')
            save_prediction(path, pred, ep.targets, dict(record, method=name, checkpoint_sha256=receipt['checkpoint_sha256']))
            body = exporter.convert(pred.mesh_world)
            if not all(torch.isfinite(v).all() for k,v in body.items() if k != 'faces'):
                raise FloatingPointError('Nonfinite converted full body')
            np.savez_compressed(dest / (name+'_body.npz'), **{k:v.cpu().numpy() for k,v in body.items()},
                                root_world=pred.root_world.cpu().numpy(), frame_ids=ep.targets.frame_ids.cpu().numpy(), timestamps=ep.targets.timestamps.cpu().numpy())
            variants[name] = dict(record, sha256=sha256_file(path), body_sha256=sha256_file(dest / (name+'_body.npz')),
                                  converter=exporter.provenance)
        write(dest / 'receipt.json', dict(common, input_unavailable=False, variants=variants))
        print('predicted', checkpoint.parent.name, row['job']['id'], record['status'], flush=True)
    a.close()
