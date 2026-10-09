import torch
from motionttt.ttt.guidance import FiniteCurvatureAccelerationNorm

def test_native_value_and_first_gradient_exact():
    gen=torch.Generator().manual_seed(91)
    x=torch.randn(4,15,3,generator=gen,requires_grad=True)
    with torch.no_grad():x[0,:4]=0;x[1,0]=1e-9
    native=torch.linalg.vector_norm(x,dim=2);safe=FiniteCurvatureAccelerationNorm.apply(x)
    assert torch.equal(native,safe)
    gn=torch.autograd.grad(native.sum(),x)[0];gs=torch.autograd.grad(safe.sum(),x)[0]
    assert torch.equal(gn,gs)

def test_zero_norm_high_derivatives_finite():
    x=torch.zeros(4,15,3,requires_grad=True)
    with torch.no_grad():x[1,0]=torch.tensor([.3,.2,.1])
    loss=FiniteCurvatureAccelerationNorm.apply(x).mean(-1).square().mean()
    for _ in range(3):
        grad=torch.autograd.grad(loss,x,create_graph=True)[0]
        assert torch.isfinite(grad).all()
        loss=grad.sum()

def test_nonzero_double_backward_matches_calculus():
    x=torch.randn(2,3,3,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(FiniteCurvatureAccelerationNorm.apply,(x,))
    assert torch.autograd.gradgradcheck(FiniteCurvatureAccelerationNorm.apply,(x,))
