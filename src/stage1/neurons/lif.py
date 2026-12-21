"""Discrete-time Leaky Integrate-and-Fire (LIF) neuron with reset-by-subtraction (B03)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .surrogate import spike_fn


class LIFNeuron(nn.Module):
    """LIF neuron per Bab II.6:

        u_t = beta * u_{t-1} + I_t
        s_t = H(u_t - v_th)
        u_t <- u_t - v_th * s_t   (reset-by-subtraction)
    """

    def __init__(
        self,
        beta: float = 0.875,
        v_th: float = 1.0,
        surrogate_alpha: float = 2.0,
    ):
        super().__init__()
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {beta}")
        self.register_buffer("beta", torch.tensor(float(beta)))
        self.v_th = nn.Parameter(torch.tensor(float(v_th)), requires_grad=False)
        self.u0 = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.surrogate_alpha = surrogate_alpha
        self.last_stats: Dict[str, float] = {}

    def step(
        self, current: torch.Tensor, u_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single discrete-time update."""
        u = self.beta * u_prev + current
        s = spike_fn(u - self.v_th, self.surrogate_alpha)
        u_next = u - self.v_th * s
        return s, u_next

    def forward(
        self, current_seq: torch.Tensor, u_init: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process [T, ...] synaptic current sequence -> (spikes [T, ...], u_mem [T, ...])."""
        T = current_seq.shape[0]
        if u_init is None:
            u = torch.full_like(current_seq[0], float(self.u0.item()))
        else:
            u = u_init

        spikes = []
        mems = []
        for t in range(T):
            s_t, u = self.step(current_seq[t], u)
            spikes.append(s_t)
            mems.append(u)

        s_all = torch.stack(spikes, dim=0)
        u_all = torch.stack(mems, dim=0)
        with torch.no_grad():
            rate = float(s_all.mean().item())
            self.last_stats = {
                "firing_rate": rate,
                "sparsity": 1.0 - rate,
                "spike_sum": float(s_all.sum().item()),
                "spike_count": int(s_all.numel()),
            }
        return s_all, u_all
