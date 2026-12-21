"""Surrogate gradient functions for binary Heaviside spiking activation."""

from __future__ import annotations

import math
import torch


class ATanSurrogate(torch.autograd.Function):
    """ATan surrogate gradient (Fang et al. / Neftci et al., 2019)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        grad = (alpha / 2.0) / (1.0 + (math.pi / 2.0 * alpha * x).pow(2))
        return grad_output * grad, None


def spike_fn(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    return ATanSurrogate.apply(x, alpha)
