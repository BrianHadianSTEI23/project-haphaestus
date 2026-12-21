"""
Spike-Driven Current-Domain Residual Connection (Section 7.4).
  I_res[t] = sat_q8_16(I_main[t] + I_skip[t])
  Y[t]     = LIF(I_res[t])
Matches rtl/predictor/spiking_residual.sv bit-for-bit.
"""

from __future__ import annotations
from .fixed_point import sat_add_q8_16
from .lif_neuron import LIFNeuron


class SpikingResidualBlock:
    def __init__(self, dim: int, leak: int = 57344, vth: int = 32768):
        self.dim = dim
        self.neurons = [LIFNeuron(leak_factor=leak, threshold=vth) for _ in range(dim)]

    def reset(self) -> None:
        for n in self.neurons:
            n.reset(0)

    def step(self, i_main_q8_16: list[int], i_skip_q8_16: list[int], leak: int | None = None, vth: int | None = None) -> tuple[list[int], list[int], bool]:
        spikes = []
        mems = []
        any_ovf = False
        for j in range(self.dim):
            i_res, ovf_a = sat_add_q8_16(int(i_main_q8_16[j]), int(i_skip_q8_16[j]))
            res = self.neurons[j].step(i_res, leak_factor=leak, threshold=vth)
            spikes.append(res.spike_out)
            mems.append(res.membrane_out)
            any_ovf = any_ovf or ovf_a or bool(res.overflow_flag)
        return spikes, mems, any_ovf
