"""Backbone-independent contracts for episodic motion test-time training."""
from typing import Protocol, Any
import torch


class MotionTTTAdapter(Protocol):
    def initial_weight(self) -> torch.Tensor: ...
    def support_loss(self, episode: dict, weight: torch.Tensor, mode: str): ...
    def reconstruct(self, role: dict, weight: torch.Tensor, full: bool = False): ...
    def close(self): ...


def tensor_tree(value: Any, device='cpu'):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {k: tensor_tree(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [tensor_tree(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(tensor_tree(v, device) for v in value)
    return value
