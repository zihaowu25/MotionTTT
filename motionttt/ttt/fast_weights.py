"""Project-owned low-rank residual, with backbone-specific dimensions."""

from contextlib import contextmanager
import torch
import torch.nn.functional as F


class LowRankFastWeights:
    def __init__(self, target, dimension, rank=96, seed=20261005, device="cuda"):
        if not 0 < rank <= dimension:
            raise ValueError("Invalid fast-weight rank")
        self.dimension, self.rank, self.device = dimension, rank, device
        generator = torch.Generator(device="cpu").manual_seed(seed)
        q = torch.linalg.qr(
            torch.randn(dimension, rank, generator=generator), mode="reduced"
        ).Q
        self.basis = q.to(device)
        self._weight = self._basis = None
        self.handle = target.register_forward_hook(self._inject)

    def _inject(self, module, inputs, output):
        if self._weight is None:
            return output
        if not isinstance(output, torch.Tensor) or output.shape[-1] != self.dimension:
            raise ValueError(
                "Backbone block output does not match declared hidden dimension"
            )
        return (
            output
            + (F.layer_norm(output, (self.dimension,)) @ self._basis) @ self._weight.T
        )

    def initial_weight(self):
        return torch.zeros(
            self.dimension, self.rank, device=self.device, requires_grad=True
        )

    @contextmanager
    def active(self, weight, basis=None):
        previous = self._weight, self._basis
        self._weight, self._basis = weight, self.basis if basis is None else basis
        try:
            yield
        finally:
            self._weight, self._basis = previous

    def close(self):
        self.handle.remove()
