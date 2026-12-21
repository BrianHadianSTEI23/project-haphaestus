"""SNN action encoders A^(1)_SNN, A^(2)_SNN, A^(3)_SNN (B04, Gambar B.3)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..checkpoints.schema import ActionEncoderSpec
from ..neurons import build_neuron


class ActionEncoderMLPSNN(nn.Module):
    """Spiking action encoder with causal interval aggregation and continuous readout."""

    def __init__(
        self,
        spec: ActionEncoderSpec,
        timesteps: int = 4,
        neuron_type: str = "lif",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.spec = spec
        self.timesteps = int(timesteps)
        self.fc1 = nn.Linear(spec.in_dim, spec.hidden_dim)
        self.sn1 = build_neuron(neuron_type=neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.fc2 = nn.Linear(spec.hidden_dim, spec.out_dim)
        self.out_norm = nn.LayerNorm(spec.out_dim, eps=spec.norm_eps)
        self.readout_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.last_stats: Dict[str, float] = {}

    def _forward_vec(self, x: torch.Tensor) -> torch.Tensor:
        cur = self.fc1(x)
        cur_seq = cur.unsqueeze(0).expand(self.timesteps, *cur.shape).contiguous()
        spk, _ = self.sn1(cur_seq)
        out = self.fc2(spk).mean(dim=0) * self.readout_scale
        self.last_stats = dict(getattr(self.sn1, "last_stats", {}))
        return self.out_norm(out)

    def forward(self, actions: torch.Tensor, offset: int = 0) -> torch.Tensor:
        if actions.dim() == 2:
            return self._forward_vec(actions)
        B, S, D = actions.shape
        interval = self.spec.interval_size
        stride = self.spec.stride
        if interval == 1 and stride == 1 and offset == 0:
            return self._forward_vec(actions)
        if S - offset < interval:
            raise ValueError(f"Action seq len {S} with offset {offset} < interval_size {interval}")
        chunks = [
            actions[:, start : start + interval, :].reshape(B, interval * D)
            for start in range(offset, S - interval + 1, stride)
        ]
        stacked = torch.stack(chunks, dim=1)
        return self._forward_vec(stacked)
