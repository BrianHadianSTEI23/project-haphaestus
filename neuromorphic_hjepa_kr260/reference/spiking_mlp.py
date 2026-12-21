"""
Spiking synaptic layers, 2-layer LIF MLP, and Latent Readout (Sections 7.5, 15).
Exact bit-for-bit match with rtl/predictor/spiking_mlp.sv.
"""

from __future__ import annotations
import numpy as np
from .fixed_point import (
    Q4_12_SCALE,
    mul_q4_12_q4_12_to_acc,
    bias_q4_12_to_acc,
    acc_to_q8_16,
    q8_16_to_q4_12,
    sat_acc,
    sat_q4_12,
)
from .lif_neuron import LIFNeuron


def dense_current_continuous(x_q4_12: list[int] | np.ndarray, w: np.ndarray, b: np.ndarray) -> tuple[list[int], bool]:
    """
    Compute synaptic current I_j = sum_i (w[j,i] * x[i]) + b[j] in Q8.16.
    x: Q4.12 [in_dim], w: Q4.12 [out_dim, in_dim], b: Q4.12 [out_dim].
    Accumulates in 40-bit Q16.24, rounds (+128)>>8 and saturates to Q8.16.
    """
    out_dim, in_dim = w.shape
    currents = []
    any_ovf = False
    for j in range(out_dim):
        acc = bias_q4_12_to_acc(int(b[j]))
        for i in range(in_dim):
            acc, o1 = sat_acc(acc + mul_q4_12_q4_12_to_acc(int(x_q4_12[i]), int(w[j, i])))
            any_ovf = any_ovf or o1
        curr, o2 = acc_to_q8_16(acc)
        any_ovf = any_ovf or o2
        currents.append(curr)
    return currents, any_ovf


def dense_current_spikes(s_bin: list[int] | np.ndarray, w: np.ndarray, b: np.ndarray) -> tuple[list[int], bool]:
    """
    Binary spike synaptic current I_j = sum_i (w[j,i] * s[i]) + b[j] in Q8.16.
    Uses pure additions (zero multiplications): s[i]=1 adds w[j,i] << 12 to Q16.24 acc.
    """
    out_dim, in_dim = w.shape
    currents = []
    any_ovf = False
    for j in range(out_dim):
        acc = bias_q4_12_to_acc(int(b[j]))
        for i in range(in_dim):
            if int(s_bin[i]) != 0:
                acc, o1 = sat_acc(acc + (int(w[j, i]) << 12))
                any_ovf = any_ovf or o1
        curr, o2 = acc_to_q8_16(acc)
        any_ovf = any_ovf or o2
        currents.append(curr)
    return currents, any_ovf


def decode_readout(spike_counts: list[int], membranes: list[int], t_steps: int, readout_mode: int) -> tuple[list[int], bool]:
    """
    Section 15 Latent Readout:
      Mode 0 (Rate decoding):     z_j = (spike_counts[j] << 12) // max(1, T) in Q4.12
      Mode 1 (Membrane decoding): z_j = q8_16_to_q4_12(membranes[j])
    """
    out = []
    any_ovf = False
    t_div = max(1, int(t_steps))
    for cnt, u in zip(spike_counts, membranes):
        if readout_mode == 0:
            raw = (int(cnt) << 12) // t_div
            val, ovf = sat_q4_12(raw)
        else:
            val, ovf = q8_16_to_q4_12(int(u))
        out.append(val)
        any_ovf = any_ovf or ovf
    return out, any_ovf


class SpikingLinearLayer:
    """Single stateful LIF linear layer (continuous or spike input)."""

    def __init__(self, w: np.ndarray, b: np.ndarray, leak: int = 57344, vth: int = 32768):
        self.w = np.asarray(w, dtype=np.int32)
        self.b = np.asarray(b, dtype=np.int32)
        self.out_dim, self.in_dim = self.w.shape
        self.neurons = [LIFNeuron(leak_factor=leak, threshold=vth) for _ in range(self.out_dim)]

    def reset(self) -> None:
        for n in self.neurons:
            n.reset(0)

    def step(self, x: list[int] | np.ndarray, is_spike: bool = False, leak: int | None = None, vth: int | None = None) -> tuple[list[int], list[int], bool]:
        if is_spike:
            currents, ovf_c = dense_current_spikes(x, self.w, self.b)
        else:
            currents, ovf_c = dense_current_continuous(x, self.w, self.b)
        spikes = []
        mems = []
        ovf = ovf_c
        for j, n in enumerate(self.neurons):
            res = n.step(currents[j], leak_factor=leak, threshold=vth)
            spikes.append(res.spike_out)
            mems.append(res.membrane_out)
            ovf = ovf or bool(res.overflow_flag)
        return spikes, mems, ovf


class SpikingMLP:
    """
    Two-layer LIF MLP:
      H[t] = LIF(X[t] W1 + b1)
      Y[t] = LIF(H[t] W2 + b2)
      out  = D(Y[1..T])
    Matches rtl/predictor/spiking_mlp.sv bit-for-bit.
    """

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        leak: int = 57344,
        vth: int = 32768,
    ):
        self.layer1 = SpikingLinearLayer(w1, b1, leak=leak, vth=vth)
        self.layer2 = SpikingLinearLayer(w2, b2, leak=leak, vth=vth)

    def reset(self) -> None:
        self.layer1.reset()
        self.layer2.reset()

    def forward(
        self,
        x_in: list[int] | np.ndarray,
        t_steps: int = 4,
        in_is_spike: bool = False,
        readout_mode: int = 0,
        clear_before: bool = True,
        leak: int | None = None,
        vth: int | None = None,
    ) -> dict:
        if clear_before:
            self.reset()

        out_dim = self.layer2.out_dim
        spike_counts = [0] * out_dim
        spike_seq = []
        last_mems = [0] * out_dim
        any_ovf = False

        for _ in range(t_steps):
            h_spk, _, ovf1 = self.layer1.step(x_in, is_spike=in_is_spike, leak=leak, vth=vth)
            y_spk, y_mem, ovf2 = self.layer2.step(h_spk, is_spike=True, leak=leak, vth=vth)
            spike_seq.append(y_spk)
            last_mems = y_mem
            for j in range(out_dim):
                spike_counts[j] += y_spk[j]
            any_ovf = any_ovf or ovf1 or ovf2

        decoded, ovf_d = decode_readout(spike_counts, last_mems, t_steps, readout_mode)
        return {
            "output_q4_12": decoded,
            "spike_counts": spike_counts,
            "spike_seq": spike_seq,
            "membranes": last_mems,
            "overflow": int(any_ovf or ovf_d),
        }
