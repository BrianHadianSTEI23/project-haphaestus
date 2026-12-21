"""Visual input encoding methods for E^(1) when configured as SNN (Bab II.6, B04).

Strictly restricted to the three encodings in the proposal:
  - direct: constant current injection I_t = x for t = 1..T
  - rate:   Bernoulli frequency coding s_t ~ Bernoulli(clamp(x, 0, 1))
  - ttfs:   Time-to-First-Spike latency coding t_spike propto (1 - x)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DirectInputEncoder(nn.Module):
    """Repeat continuous input tensor across T simulation timesteps."""

    def __init__(self, timesteps: int = 4):
        super().__init__()
        self.timesteps = int(timesteps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0).expand(self.timesteps, *x.shape).contiguous()


class RateCodingEncoder(nn.Module):
    """Bernoulli rate coding into binary spikes in {0, 1} over T timesteps."""

    def __init__(self, timesteps: int = 4, seed: int | None = None):
        super().__init__()
        self.timesteps = int(timesteps)
        self.seed = seed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize to [0, 1] safely if outside range
        if x.min() < 0.0 or x.max() > 1.0:
            probs = torch.sigmoid(x)
        else:
            probs = x.clamp(0.0, 1.0)
        expanded = probs.unsqueeze(0).expand(self.timesteps, *probs.shape)
        if self.seed is not None:
            gen = torch.Generator(device=x.device).manual_seed(self.seed)
            rand = torch.rand(expanded.shape, device=x.device, dtype=expanded.dtype, generator=gen)
            return (rand < expanded).to(x.dtype)
        return torch.bernoulli(expanded).to(x.dtype)


class TTFSEncoder(nn.Module):
    """Time-to-First-Spike coding: larger magnitude fires at an earlier timestep."""

    def __init__(self, timesteps: int = 4, threshold: float = 0.05):
        super().__init__()
        self.timesteps = int(timesteps)
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.min() < 0.0 or x.max() > 1.0:
            norm = torch.sigmoid(x)
        else:
            norm = x.clamp(0.0, 1.0)
        # Map norm in [threshold, 1] -> t_spike in {0, ..., T-1} (1 -> 0, small -> T-1)
        t_idx = torch.floor((1.0 - norm) * (self.timesteps - 1) + 0.5).long().clamp(0, self.timesteps - 1)
        spikes = torch.zeros(self.timesteps, *x.shape, device=x.device, dtype=x.dtype)
        active = norm >= self.threshold
        for t in range(self.timesteps):
            spikes[t] = ((t_idx == t) & active).to(x.dtype)
        return spikes


def build_visual_encoder(encoding: str, timesteps: int = 4, seed: int | None = 42) -> nn.Module:
    if encoding == "direct":
        return DirectInputEncoder(timesteps=timesteps)
    if encoding == "rate":
        return RateCodingEncoder(timesteps=timesteps, seed=seed)
    if encoding == "ttfs":
        return TTFSEncoder(timesteps=timesteps)
    raise ValueError(f"Unsupported visual encoding {encoding!r}; expected 'direct', 'rate', or 'ttfs'.")
