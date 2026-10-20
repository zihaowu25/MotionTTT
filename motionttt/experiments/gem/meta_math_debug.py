"""Three-step exactness against direct autograd on a nonlinear small problem."""
import torch
from .training import recomputed_meta_gradient
from .offline import outer_loss
from .runtime import OUT,write
from motionttt.ttt.episodic import adapt_episode


def run():
    generator=torch.Generator().manual_seed(17)
    class Adapter:
        def __init__(self):self.basis=torch.nn.Parameter(torch.randn(4,2,generator=generator,dtype=torch.float64)*.2)
        def initial_weight(self):return torch.zeros(4,2,dtype=torch.float64,requires_grad=True)
        def reconstruct(self,role,weight,**kwargs):
            x=role['x'];h=torch.tanh(x+torch.sin((x@self.basis)@weight.T))
            return {'vertices_world':h[...,:3]}
        def support_loss(self,episode,weight,mode):
            loss=torch.stack([(self.reconstruct(s,weight)['vertices_world'][...,:2]-s['target']).square().mean()
                              for s in episode['supports']]).mean()
            return loss,[]
    class Geometry:
        def sparse(self,x):return x
        def root(self,x):return x.mean(1)
    a=Adapter();geometry=Geometry()
    episode=dict(contains_labels=False,supports=[dict(x=torch.randn(2,11,4,generator=generator,dtype=torch.float64),
        target=torch.randn(2,11,2,generator=generator,dtype=torch.float64)) for _ in range(2)],
        final=dict(x=torch.randn(2,11,4,generator=generator,dtype=torch.float64)))
    label=dict(sparse=torch.randn(2,11,3,generator=generator,dtype=torch.float64),root=torch.zeros(2,3,dtype=torch.float64),
        hidden=torch.ones(2,11,dtype=torch.bool))
    cfg=dict(inner_steps=3,inner_lr=.07,inner_clip=None,loss_mode='similarity')
    weight,_=adapt_episode(a,episode,cfg,meta=True)
    loss=outer_loss(a.reconstruct(episode['final'],weight),label,geometry)
    reference=torch.autograd.grad(loss,a.basis)[0]
    _,_,actual=recomputed_meta_gradient(a,episode,cfg,label,geometry)
    error=float((actual-reference).abs().max());relative=float((actual-reference).norm()/reference.norm())
    if not torch.allclose(actual,reference,atol=1e-11,rtol=1e-10):raise AssertionError((error,relative))
    write(OUT/'debug/meta_math_acceptance.json',dict(passed=True,inner_steps=3,float64=True,
        nonlinear_support_and_outer=True,max_abs=error,relative_l2=relative))
    print('three-step nonlinear direct-autograd agreement',error,relative,flush=True)
