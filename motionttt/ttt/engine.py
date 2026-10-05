"""Per-video fast-weight lifecycle and fixed-step test-time training."""
import time
import torch
from .geometry import recovery_loss, InvalidObservationGeometry
from .sampling import sample_support, decode_fixed_root

INNER_LR = .006968142606265848

def adapt(adapter,cache,episode,*,mode='similarity',steps=3,lr=INNER_LR,meta=False,chunk_size=2):
    # Fast weights never survive this call/video. A may be offline learned.
    weight = adapter.initial_weight()
    trace = []
    for step in range(steps):
        loss,diagnostics = recovery_loss(adapter,cache,episode,weight,mode,chunk_size)
        gradient = torch.autograd.grad(loss,weight,create_graph=meta)[0]
        if not torch.isfinite(gradient).all():
            raise InvalidObservationGeometry('Nonfinite fast-weight gradient')
        trace.append({'step':step+1,'loss':float(loss.detach()),'gradient_norm':float(gradient.detach().norm()),
                      'weight_norm_before':float(weight.detach().norm()),'support':diagnostics})
        weight = weight-lr*gradient
        if not meta:
            weight = weight.detach().requires_grad_(True)
    return weight,trace

def predict(adapter,cache,episode,*,mode='similarity',steps=3,lr=INNER_LR,chunk_size=2):
    if episode.labels is not None:
        raise ValueError('Prediction rejects body labels')
    start=time.perf_counter()
    base,_ = adapter.generate(cache['final'],adapter.initial_weight())
    if steps == 0:
        return base,{'status':'complete','steps':0,'trace':[],'weight_norm':0.,
                     'seconds':time.perf_counter()-start,'labels_read':False}
    try:
        weight,trace=adapt(adapter,cache,episode,mode=mode,steps=steps,lr=lr,chunk_size=chunk_size)
        prediction,_=adapter.generate(cache['final'],weight)
        if not torch.isfinite(prediction.mesh_world).all():
            raise InvalidObservationGeometry('Nonfinite generated mesh')
        if not torch.equal(prediction.root_world,base.root_world):
            raise RuntimeError('Frozen-root contract violated')
        return prediction,{'status':'complete','steps':steps,'trace':trace,'weight_norm':float(weight.detach().norm()),
                           'seconds':time.perf_counter()-start,'labels_read':False}
    except InvalidObservationGeometry as exc:
        return base,{'status':'fallback','reason':str(exc),'seconds':time.perf_counter()-start,'labels_read':False}

def final_training_prediction(adapter,cache,weight):
    return decode_fixed_root(adapter,cache,sample_support(adapter,[cache],weight)[0])
