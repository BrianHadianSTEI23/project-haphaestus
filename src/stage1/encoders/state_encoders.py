"""Higher-level SNN state encoders E^(2)_SNN and E^(3)_SNN (B04, Gambar B.2)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..checkpoints.schema import LatentEncoderSpec
from ..neurons import build_neuron


class LatentEncoderMLPSNN(nn.Module):
    """Spiking MLP state encoder operating on windows of z^(l-1) with stride s_l=2.

    Uses LIF or LNM dynamics across T timesteps and outputs a continuous latent readout
    z^(l) matching the ANN interface shape [B, S_out, D_out].
    """

    def __init__(
        self,
        spec: LatentEncoderSpec,
        timesteps: int = 4,
        neuron_type: str = "lif",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.spec = spec
        self.timesteps = int(timesteps)
        self.in_norm = nn.LayerNorm(spec.in_dim, eps=spec.norm_eps)
        self.fc1 = nn.Linear(spec.in_dim, spec.hidden_dim)
        self.sn1 = build_neuron(neuron_type=neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.fc2 = nn.Linear(spec.hidden_dim, spec.out_dim)
        self.out_norm = nn.LayerNorm(spec.out_dim, eps=spec.norm_eps)
        self.readout_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.last_stats: Dict[str, float] = {}

    def _forward_vec(self, x: torch.Tensor) -> torch.Tensor:
        # [..., in_dim] -> normalize -> repeat over T -> fc1 -> SN -> fc2 -> avg over T (continuous readout)
        x_norm = self.in_norm(x)
        cur = self.fc1(x_norm)
        cur_seq = cur.unsqueeze(0).expand(self.timesteps, *cur.shape).contiguous()
        spk, _ = self.sn1(cur_seq)
        out_seq = self.fc2(spk)
        out = out_seq.mean(dim=0) * self.readout_scale
        self.last_stats = dict(getattr(self.sn1, "last_stats", {}))
        return self.out_norm(out)

    def forward(self, z_prev: torch.Tensor) -> torch.Tensor:
        if z_prev.dim() == 2:
            return self._forward_vec(z_prev)
        B, S, D = z_prev.shape
        w = self.spec.window_size
        stride = self.spec.stride
        if S < w:
            raise ValueError(f"Sequence length {S} < window_size {w}")
        windows = [
            z_prev[:, start : start + w, :].reshape(B, w * D)
            for start in range(0, S - w + 1, stride)
        ]
        stacked = torch.stack(windows, dim=1)
        return self._forward_vec(stacked)
