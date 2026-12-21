"""
Hierarchical State Encoder (Section 12).
Each upper level l uses a two-layer LIF MLP with temporal stride support:
  h^(l) = LIF(z^(l-1) W_{s1}^(l) + b_{s1}^(l))
  z^(l) = D(LIF(h^(l) W_{s2}^(l) + b_{s2}^(l)))
Supports configurable temporal stride (s_1=1, s_2=2, s_3=4) distinct from
internal SNN simulation steps T. Pointwise (window=1) by default.
"""

from __future__ import annotations
import numpy as np
from .spiking_mlp import SpikingMLP


class HierarchicalStateEncoder:
    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        stride: int = 2,
        leak: int = 57344,
        vth: int = 32768,
    ):
        self.stride = max(1, int(stride))
        self.mlp = SpikingMLP(w1, b1, w2, b2, leak=leak, vth=vth)

    def reset(self) -> None:
        self.mlp.reset()

    def should_sample(self, tick: int) -> bool:
        return (int(tick) % self.stride) == 0

    def forward(
        self,
        z_lower_q4_12: list[int],
        t_steps: int = 4,
        readout_mode: int = 0,
        clear_before: bool = True,
    ) -> dict:
        return self.mlp.forward(
            z_lower_q4_12,
            t_steps=t_steps,
            in_is_spike=False,
            readout_mode=readout_mode,
            clear_before=clear_before,
        )
