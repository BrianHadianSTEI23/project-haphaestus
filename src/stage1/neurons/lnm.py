"""Polynomial Learnable Neuron Model (LNM, Jahns et al., 2025) with Horner evaluation (B03)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .lif import LIFNeuron
from .surrogate import spike_fn


class LNMNeuron(nn.Module):
    """LNM neuron per Bab II.7 (Eq. II.15–II.16):

        u_t = sum_{i=0}^{N} c_i * u_{t-1}^i + I_t - v_th * s_{t-1}
        s_t = H(u_t - v_th)

    Polynomial P_N(u_{t-1}) is evaluated with Horner's scheme (O(N) multiply-adds):
        P_N(u) = (...((c_N * u + c_{N-1}) * u + c_{N-2})...) * u + c_0

    Special case LIF: N=1, c_0=0, c_1=beta (with reset applied post-step or lagged s_{t-1}).
    """

    def __init__(
        self,
        degree: int = 2,
        init_coeffs: Optional[Sequence[float]] = None,
        v_th: float = 1.0,
        beta_init: float = 0.875,
        surrogate_alpha: float = 2.0,
    ):
        super().__init__()
        if degree not in (1, 2, 3):
            raise ValueError(f"LNM degree must be 1 (LIF special case), 2, or 3; got {degree}")
        self.degree = degree
        if init_coeffs is not None:
            if len(init_coeffs) != degree + 1:
                raise ValueError(f"Expected {degree + 1} coeffs for degree {degree}, got {len(init_coeffs)}")
            coeffs = torch.tensor(list(init_coeffs), dtype=torch.float32)
        else:
            coeffs = torch.zeros(degree + 1, dtype=torch.float32)
            coeffs[1] = float(beta_init)
        self.coeffs = nn.Parameter(coeffs, requires_grad=True)
        self.v_th = nn.Parameter(torch.tensor(float(v_th)), requires_grad=False)
        self.u0 = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.surrogate_alpha = surrogate_alpha
        self.frozen = False
        self.last_stats: Dict[str, float] = {}

    def freeze_coefficients(self) -> None:
        """Freeze polynomial coefficients c_i as fixed constants for FPGA inference."""
        self.coeffs.requires_grad_(False)
        self.frozen = True

    def unfreeze_coefficients(self) -> None:
        self.coeffs.requires_grad_(True)
        self.frozen = False

    def eval_poly_horner(self, u: torch.Tensor) -> torch.Tensor:
        """Evaluate P_N(u) = sum_{i=0}^N c_i u^i using Horner's scheme."""
        acc = torch.full_like(u, 0.0) + self.coeffs[self.degree]
        for i in range(self.degree - 1, -1, -1):
            acc = acc * u + self.coeffs[i]
        return acc

    def eval_poly_direct(self, u: torch.Tensor) -> torch.Tensor:
        """Direct power sum evaluation (for numerical verification against Horner)."""
        acc = torch.zeros_like(u)
        for i in range(self.degree + 1):
            acc = acc + self.coeffs[i] * (u ** i)
        return acc

    def step(
        self, current: torch.Tensor, u_prev: torch.Tensor, s_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        poly = self.eval_poly_horner(u_prev)
        u = poly + current - self.v_th * s_prev
        s = spike_fn(u - self.v_th, self.surrogate_alpha)
        return s, u

    def forward(
        self, current_seq: torch.Tensor, u_init: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T = current_seq.shape[0]
        if u_init is None:
            u = torch.full_like(current_seq[0], float(self.u0.item()))
        else:
            u = u_init
        s_prev = torch.zeros_like(u)

        spikes = []
        mems = []
        for t in range(T):
            s_t, u = self.step(current_seq[t], u, s_prev)
            s_prev = s_t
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


def build_neuron(
    neuron_type: str = "lif",
    beta: float = 0.875,
    v_th: float = 1.0,
    lnm_degree: int = 2,
    surrogate_alpha: float = 2.0,
) -> nn.Module:
    if neuron_type == "lif":
        return LIFNeuron(beta=beta, v_th=v_th, surrogate_alpha=surrogate_alpha)
    if neuron_type == "lnm":
        return LNMNeuron(
            degree=lnm_degree, v_th=v_th, beta_init=beta, surrogate_alpha=surrogate_alpha
        )
    raise ValueError(f"Unsupported neuron_type {neuron_type!r}; expected 'lif' or 'lnm'.")
