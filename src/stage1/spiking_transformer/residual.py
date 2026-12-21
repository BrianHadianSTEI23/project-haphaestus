"""Binary-preserving residual shortcuts (Bab II.10, B06):
  - YaoMembraneShortcut (Yao-MS, Yao et al., 2023): sum in membrane domain before SN(.)
  - MultiLRA (Shen et al., 2024): multi-branch Boolean logic bank {AND, OR, XOR, IAND}
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ..neurons import build_neuron
from ..neurons.surrogate import spike_fn


class YaoMembraneShortcut(nn.Module):
    """Membrane shortcut: U'_l = I_sub(S_{l-1}) + U_{l-1}, S'_l = SN(U'_l) in {0, 1}."""

    def __init__(
        self,
        neuron_type: str = "lif",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.sn = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)

    def forward(
        self, sub_current: torch.Tensor, identity_mem: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns binary spike tensor S'_l in {0,1} and updated membrane U'_l."""
        combined = sub_current + identity_mem
        s_out, u_out = self.sn(combined)
        return s_out, u_out


class MultiLRA(nn.Module):
    """Multi-Logical Residual Architecture (Shen et al., 2024).

    Combines binary sub-block spike output S_sub and binary identity spike S_id using
    the Boolean operator bank {AND, OR, XOR, IAND} with differentiable surrogate mix.
    """

    def __init__(self, embed_dim: int, surrogate_alpha: float = 2.0):
        super().__init__()
        self.surrogate_alpha = surrogate_alpha
        # Learnable gate logits over the 4 Boolean operators [AND, OR, XOR, IAND]
        self.op_logits = nn.Parameter(torch.zeros(4, embed_dim))

    def forward(
        self, s_sub: torch.Tensor, s_id: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Both inputs are binarized via surrogate spike_fn if not already binary.

        Returns (binary_out in {0, 1}, binary_out) preserving strict {0, 1} domain.
        """
        a = spike_fn(s_sub - 0.5, self.surrogate_alpha) if (s_sub.min() < 0 or s_sub.max() > 1) else s_sub
        b = spike_fn(s_id - 0.5, self.surrogate_alpha) if (s_id.min() < 0 or s_id.max() > 1) else s_id

        # Differentiable relaxations matching exact Boolean truth tables on {0, 1}:
        op_and = a * b                         # AND
        op_or = a + b - a * b                  # OR
        op_xor = a + b - 2.0 * a * b           # XOR
        op_iand = (1.0 - a) * b                # IAND (NOT a AND b)

        weights = torch.softmax(self.op_logits, dim=0)  # [4, D]
        mixed = (
            weights[0] * op_and
            + weights[1] * op_or
            + weights[2] * op_xor
            + weights[3] * op_iand
        )
        out_bin = spike_fn(mixed - 0.5, self.surrogate_alpha)
        return out_bin, out_bin


def build_residual(
    residual_type: str,
    embed_dim: int,
    neuron_type: str = "lif",
    beta: float = 0.875,
    v_th: float = 1.0,
    lnm_degree: int = 2,
) -> nn.Module:
    if residual_type == "yao_ms":
        return YaoMembraneShortcut(
            neuron_type=neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree
        )
    if residual_type == "multi_lra":
        return MultiLRA(embed_dim=embed_dim)
    raise ValueError(f"Unsupported residual_type {residual_type!r}; expected 'yao_ms' or 'multi_lra'.")
