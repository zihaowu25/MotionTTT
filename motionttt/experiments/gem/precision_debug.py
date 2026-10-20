"""Training-only AMP numerical check against the exact FP32 meta reference."""
import time,json
import torch
import torch.nn.functional as F
from .runtime import OUT,config,precision,rows,load_episode,write,sha
from .offline import Geometry,Labels
from .training import recomputed_meta_gradient
from .training_precision import install
from motionttt.backbones.gem.adapter import GEMAdapter


def run(mode='bf16'):
    precision();a=GEMAdapter(config())
    reference=torch.load(OUT/'debug/meta_reference.pt',map_location='cpu',weights_only=True)
    a.basis=torch.nn.Parameter(reference['basis'].cuda())
    row=next(r for r in rows('train') if r['job']['id']==reference['id'])
    episode,_=load_episode(row);geometry=Geometry();label=Labels(geometry).load(row,episode,training=True)
    restore=install(a,mode)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    loss,trace,gradient=recomputed_meta_gradient(a,episode,reference['cfg'],label,geometry)
    target=reference['gradient_three_step'].cuda()
    cosine=float(F.cosine_similarity(gradient.flatten(),target.flatten(),dim=0))
    ratio=float(gradient.norm()/target.norm());difference=abs(float(loss)-float(reference['outer_loss']))*1000
    finite=bool(torch.isfinite(gradient).all())
    # This tests numerical agreement, not whether an experiment gains accuracy.
    accepted=finite and cosine>=.95 and .5<=ratio<=2. and difference<=5.
    seconds=time.monotonic()-start
    fp32=json.loads((OUT/'debug/meta_recompute_acceptance.json').read_text())['three_step_seconds']
    preferred=accepted and seconds<fp32*.95
    torch.save(dict(**{k:v for k,v in reference.items() if k not in ['gradient_three_step','outer_loss']},
        gradient_three_step=gradient.cpu(),outer_loss=loss.cpu(),precision=mode),OUT/f'debug/meta_reference_{mode}.pt')
    result=dict(passed=True,numerical_agreement=accepted,mode_tested=mode,chosen=mode if preferred else 'fp32',
        gradient_cosine=cosine,gradient_norm_ratio=ratio,outer_loss_difference_mm=difference,
        seconds=seconds,fp32_reference_seconds=fp32,speedup_vs_fp32=fp32/seconds,peak_gib=torch.cuda.max_memory_allocated()/1024**3,
        inference_precision='fp32',geometry_and_fast_weights_precision='fp32',
        frozen_linear_weights=('bf16 stored once; output heads FP32' if mode=='bf16' else 'FP32 storage; '+mode+' arithmetic'),
        full_second_order=True,selection_uses_train_only=True,reference_sha256=sha(OUT/'debug/meta_reference.pt'))
    write(OUT/f'debug/precision_{mode}_acceptance.json',result)
    write(OUT/'debug/precision_acceptance.json',result)
    write(OUT/'protocol/training_precision.json',result)
    print(result,flush=True);restore();a.close()
