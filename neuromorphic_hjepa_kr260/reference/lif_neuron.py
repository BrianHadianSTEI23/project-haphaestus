"""
Leaky Integrate-and-Fire (LIF) neuron golden reference (Section 5).
Exact cycle-by-cycle and bit-by-bit match with rtl/neuron/lif_neuron.sv.
"""

from __future__ import annotations
from dataclasses import dataclass
from .fixed_point import (
    Q8_16_MIN,
    Q8_16_MAX,
    mul_q8_16_uq0_16,
    sat_add_q8_16,
    sat_sub_q8_16,
    sat_q8_16,
)


@dataclass
class LIFStepResult:
    spike_out: int
    membrane_out: int
    overflow_flag: int


class LIFNeuron:
    """
    Stateful fixed-point LIF neuron with subtractive reset:
      u_dec        = round_sat_q8_16(beta * u[t])
      u_pre[t+1]   = sat_q8_16(u_dec + I[t])
      s[t+1]       = 1 if u_pre[t+1] >= V_th else 0
      u[t+1]       = sat_q8_16(u_pre[t+1] - V_th) if s[t+1] == 1 else u_pre[t+1]
    """

    def __init__(
        self,
        leak_factor: int = 57344,      # 0.875 in UQ0.16
        threshold: int = 65536,        # 1.0 in Q8.16
        membrane_init: int = 0,
        u_min: int = Q8_16_MIN,
        u_max: int = Q8_16_MAX,
    ):
        self.leak_factor = int(leak_factor) & 0xFFFF
        self.threshold = int(threshold)
        self.u_min = int(u_min)
        self.u_max = int(u_max)
        self.membrane, _ = sat_q8_16(int(membrane_init), self.u_min, self.u_max)

    def reset(self, membrane_init: int = 0) -> None:
        self.membrane, _ = sat_q8_16(int(membrane_init), self.u_min, self.u_max)

    def step(
        self,
        input_current: int,
        leak_factor: int | None = None,
        threshold: int | None = None,
        clear_state: bool = False,
        membrane_init: int = 0,
    ) -> LIFStepResult:
        if clear_state:
            self.reset(membrane_init)
            return LIFStepResult(spike_out=0, membrane_out=self.membrane, overflow_flag=0)

        beta = self.leak_factor if leak_factor is None else (int(leak_factor) & 0xFFFF)
        v_th = self.threshold if threshold is None else int(threshold)

        u_dec, ovf1 = mul_q8_16_uq0_16(self.membrane, beta)
        u_pre, ovf2 = sat_add_q8_16(u_dec, int(input_current), self.u_min, self.u_max)

        if u_pre >= v_th:
            spike = 1
            u_next, ovf3 = sat_sub_q8_16(u_pre, v_th, self.u_min, self.u_max)
        else:
            spike = 0
            u_next = u_pre
            ovf3 = False

        self.membrane = u_next
        ovf = 1 if (ovf1 or ovf2 or ovf3) else 0
        return LIFStepResult(spike_out=spike, membrane_out=self.membrane, overflow_flag=ovf)
