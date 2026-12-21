"""
Primitive Action Encoder (Section 10) & Recurrent ALIF Macro-Action Encoder (Section 11).
Exact bit-for-bit match with rtl/encoder/primitive_action_encoder.sv & macro_action_encoder.sv.
"""

from __future__ import annotations
import numpy as np
from .fixed_point import (
    mul_q4_12_q4_12_to_acc,
    bias_q4_12_to_acc,
    acc_to_q8_16,
    sat_acc,
)
from .alif_neuron import ALIFNeuron
from .spiking_mlp import SpikingMLP, decode_readout


class PrimitiveActionEncoder:
    """Section 10: Two-layer LIF MLP encoding commanded robot action a_t -> z_a."""

    def __init__(self, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, leak: int = 57344, vth: int = 32768):
        self.mlp = SpikingMLP(w1, b1, w2, b2, leak=leak, vth=vth)

    def reset(self) -> None:
        self.mlp.reset()

    def forward(self, a_t_q4_12: list[int], t_steps: int = 4, readout_mode: int = 0, clear_before: bool = True) -> dict:
        return self.mlp.forward(a_t_q4_12, t_steps=t_steps, in_is_spike=False, readout_mode=readout_mode, clear_before=clear_before)


class MacroActionEncoder:
    """
    Section 11: Recurrent ALIF-inspired upper-level action aggregator.
    Processes a sequence of K lower-level action embeddings z_a[0..K-1],
    running T simulation steps per action token (total K*T steps):
      I_j[step] = sum_i (W_in[j,i] * z_a[k,i]) + sum_m (W_rec[j,m] * s_prev[m]) + b[j]
      (s[step], u[step], b_tr[step]) = ALIF_j(I_j[step])
    Readout decodes spike rate over K*T steps or final membrane potential.

    NOTE: Proposed neuromorphic replacement for H-JEPA's upper-level Transformer
          action encoder, not mathematically identical to it.
    """

    def __init__(
        self,
        w_in: np.ndarray,
        w_rec: np.ndarray,
        b: np.ndarray,
        beta_u: int = 57344,
        beta_b: int = 57344,
        v_base: int = 32768,
        rho: int = 1024,
    ):
        self.w_in = np.asarray(w_in, dtype=np.int32)
        self.w_rec = np.asarray(w_rec, dtype=np.int32)
        self.b = np.asarray(b, dtype=np.int32)
        self.out_dim, self.in_dim = self.w_in.shape
        self.neurons = [
            ALIFNeuron(beta_u=beta_u, beta_b=beta_b, v_base=v_base, rho=rho)
            for _ in range(self.out_dim)
        ]

    def reset(self) -> None:
        for n in self.neurons:
            n.reset(0)

    def forward(
        self,
        action_seq_q4_12: list[list[int]],
        t_steps_per_tok: int = 4,
        readout_mode: int = 0,
        clear_before: bool = True,
    ) -> dict:
        if clear_before:
            self.reset()

        prev_spikes = [0] * self.out_dim
        spike_counts = [0] * self.out_dim
        last_mems = [0] * self.out_dim
        any_ovf = False
        total_steps = len(action_seq_q4_12) * t_steps_per_tok

        for z_a in action_seq_q4_12:
            for _ in range(t_steps_per_tok):
                next_spikes = [0] * self.out_dim
                for j in range(self.out_dim):
                    acc = bias_q4_12_to_acc(int(self.b[j]))
                    for i in range(self.in_dim):
                        acc, o1 = sat_acc(acc + mul_q4_12_q4_12_to_acc(int(z_a[i]), int(self.w_in[j, i])))
                        any_ovf = any_ovf or o1
                    for m in range(self.out_dim):
                        if prev_spikes[m]:
                            acc, o2 = sat_acc(acc + (int(self.w_rec[j, m]) << 12))
                            any_ovf = any_ovf or o2
                    curr, o3 = acc_to_q8_16(acc)
                    res = self.neurons[j].step(curr)
                    next_spikes[j] = res.spike_out
                    last_mems[j] = res.membrane_out
                    spike_counts[j] += res.spike_out
                    any_ovf = any_ovf or o3 or bool(res.overflow_flag)
                prev_spikes = next_spikes

        decoded, ovf_d = decode_readout(spike_counts, last_mems, max(1, total_steps), readout_mode)
        return {
            "output_q4_12": decoded,
            "spike_counts": spike_counts,
            "membranes": last_mems,
            "adapt_traces": [n.adapt_trace for n in self.neurons],
            "overflow": int(any_ovf or ovf_d),
        }
