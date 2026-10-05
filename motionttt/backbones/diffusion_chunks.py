"""Batch independent support/noise states before a shared fast-weight update."""
import torch

def replay_chunk(adapter, caches, weight):
    states=[(c,s) for c in caches for s in c['trajectory']]
    if not states:raise ValueError('Empty replay chunk')
    length=states[0][1]['x'].shape[1]
    if any(s['x'].shape[1]!=length for _,s in states):raise ValueError('Pad episodes before chunk batching')
    batch={k:torch.cat([c['batch'][k] for c,_ in states],0)
           for k in ['lo6d_mesh_lift','lo6d_vel_lift','valid_frame']}
    x=torch.cat([s['x'] for _,s in states],0);t=torch.cat([s['t'] for _,s in states],0)
    with adapter.active(weight):
        cond=adapter.process.model.prepare_cond(batch,length)
        x0=adapter.process(x,t,**cond)
    return [adapter.decode(x0[i:i+1],c['batch'],c['root_weights'],False)
            for i,(c,_) in enumerate(states)]
