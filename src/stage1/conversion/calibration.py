"""Per-layer ANN-to-SNN calibration (Li et al., 2021; Ding et al., 2021) — B05.

Minimizes ||A^(l) - Phi^(l)||_2^2 by calibrating:
  - neuron threshold v_th
  - initial membrane potential u_0
  - readout scale factor
  - optional light bias calibration
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from ..neurons.lif import LIFNeuron
from ..neurons.lnm import LNMNeuron


def collect_spike_stats(module: nn.Module) -> Dict[str, float]:
    """Aggregate spike firing rate and sparsity across all spiking neurons in a module."""
    rates = []
    spike_sum = 0.0
    spike_count = 0
    for m in module.modules():
        if isinstance(m, (LIFNeuron, LNMNeuron)) and m.last_stats:
            rates.append(m.last_stats.get("firing_rate", 0.0))
            spike_sum += m.last_stats.get("spike_sum", 0.0)
            spike_count += int(m.last_stats.get("spike_count", 0))
    mean_rate = float(sum(rates) / len(rates)) if rates else 0.0
    return {
        "mean_firing_rate": mean_rate,
        "spike_sparsity": 1.0 - mean_rate,
        "total_spike_sum": spike_sum,
        "total_spike_count": spike_count,
    }


def calibrate_module(
    snn_mod: nn.Module,
    ann_mod: nn.Module,
    forward_fn: Callable[[nn.Module], torch.Tensor],
    steps: int = 20,
    lr: float = 0.05,
    calibrate_bias: bool = True,
) -> Dict[str, float]:
    """Optimize per-layer v_th, u0, readout_scale (and optional output bias) to match ANN target."""
    ann_mod.eval()
    with torch.no_grad():
        target = forward_fn(ann_mod).detach()
        pred_before = forward_fn(snn_mod)
        loss_before = float(torch.mean((target - pred_before) ** 2).item())

    # Temporarily enable gradients only on calibration parameters
    params = []
    saved_req = []
    for name, p in snn_mod.named_parameters():
        is_cal = (
            name.endswith("v_th")
            or name.endswith("u0")
            or name.endswith("readout_scale")
            or (calibrate_bias and name.endswith("out_proj.bias"))
            or (calibrate_bias and name.endswith("fc2.bias"))
        )
        saved_req.append((p, p.requires_grad))
        p.requires_grad_(is_cal)
        if is_cal:
            params.append(p)

    if params:
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            pred = forward_fn(snn_mod)
            loss = torch.mean((target - pred) ** 2)
            loss.backward()
            opt.step()
            # Keep threshold strictly positive
            with torch.no_grad():
                for name, p in snn_mod.named_parameters():
                    if name.endswith("v_th"):
                        p.clamp_(min=0.05, max=10.0)

    # Restore requires_grad flags
    for p, req in saved_req:
        p.requires_grad_(req)

    with torch.no_grad():
        pred_after = forward_fn(snn_mod)
        loss_after = float(torch.mean((target - pred_after) ** 2).item())
        stats = collect_spike_stats(snn_mod)

    return {
        "mse_before": loss_before,
        "mse_after": loss_after,
        "improvement_pct": (100.0 * (loss_before - loss_after) / max(loss_before, 1e-12)),
        **stats,
    }
