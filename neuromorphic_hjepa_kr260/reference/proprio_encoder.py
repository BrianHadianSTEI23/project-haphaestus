"""
Proprioceptive Encoder (Section 8) & Multimodal Latent Fusion (Section 9).
"""

from __future__ import annotations
import numpy as np
from .spiking_mlp import SpikingMLP, SpikingLinearLayer, decode_readout


class ProprioEncoder:
    """Two-layer LIF MLP: 13 -> 16 -> 8 with signed current encoding."""

    def __init__(self, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, leak: int = 57344, vth: int = 32768):
        self.mlp = SpikingMLP(w1, b1, w2, b2, leak=leak, vth=vth)

    def reset(self) -> None:
        self.mlp.reset()

    def forward(self, x_p_q4_12: list[int], t_steps: int = 4, readout_mode: int = 0, clear_before: bool = True) -> dict:
        return self.mlp.forward(x_p_q4_12, t_steps=t_steps, in_is_spike=False, readout_mode=readout_mode, clear_before=clear_before)


class LatentFusion:
    """Section 9: z_concat = [z_v, z_p], z_fused = D(LIF(z_concat W_f + b_f))."""

    def __init__(self, wf: np.ndarray, bf: np.ndarray, vis_dim: int, proprio_dim: int, leak: int = 57344, vth: int = 32768):
        assert wf.shape[1] == vis_dim + proprio_dim, (
            f"Fusion dimension mismatch: wf expects {wf.shape[1]}, got vis({vis_dim})+proprio({proprio_dim})"
        )
        self.vis_dim = vis_dim
        self.proprio_dim = proprio_dim
        self.layer = SpikingLinearLayer(wf, bf, leak=leak, vth=vth)

    def reset(self) -> None:
        self.layer.reset()

    def forward(self, z_v: list[int], z_p: list[int], t_steps: int = 4, readout_mode: int = 0, clear_before: bool = True) -> dict:
        assert len(z_v) == self.vis_dim and len(z_p) == self.proprio_dim
        if clear_before:
            self.reset()
        z_concat = list(z_v) + list(z_p)
        counts = [0] * self.layer.out_dim
        last_mems = [0] * self.layer.out_dim
        any_ovf = False
        for _ in range(t_steps):
            spk, mems, ovf = self.layer.step(z_concat, is_spike=False)
            for j in range(self.layer.out_dim):
                counts[j] += spk[j]
            last_mems = mems
            any_ovf = any_ovf or ovf
        decoded, ovf_d = decode_readout(counts, last_mems, t_steps, readout_mode)
        return {
            "output_q4_12": decoded,
            "spike_counts": counts,
            "membranes": last_mems,
            "overflow": int(any_ovf or ovf_d),
        }
