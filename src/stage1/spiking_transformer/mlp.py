"""FIXED Spike-driven MLP Yao (Yao et al., 2023) — Bab I.4 & II.10."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..neurons import build_neuron


class YaoSpikeMLP(nn.Module):
    """Two linear projections interleaved with folded LayerNorm and spiking activation SN(.).

    This MLP architecture is FIXED across all Stage I internal SNN combinations (B06, B10).
    """

    def __init__(
        self,
        embed_dim: int,
        mlp_ratio: float = 4.0,
        neuron_type: str = "lif",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        hidden = int(round(embed_dim * mlp_ratio))
        self.sn_in = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden, eps=norm_eps)
        self.sn1 = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.fc2 = nn.Linear(hidden, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.last_stats: Dict[str, float] = {}

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq: [T, B, N, D] -> [T, B, N, D]."""
        s_in, _ = self.sn_in(x_seq)
        h = self.norm1(self.fc1(s_in))
        s_mid, _ = self.sn1(h)
        out = self.norm2(self.fc2(s_mid))
        with torch.no_grad():
            self.last_stats = {
                "in_rate": float(s_in.mean().item()),
                "mid_rate": float(s_mid.mean().item()),
            }
        return out
