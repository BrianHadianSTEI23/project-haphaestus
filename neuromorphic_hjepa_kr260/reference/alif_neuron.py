"""
Adaptive Leaky Integrate-and-Fire (ALIF) neuron golden reference (Section 11).
Exact cycle-by-cycle and bit-by-bit match with rtl/neuron/alif_neuron.sv.

Update ordering (explicitly documented to eliminate ambiguity):
  1. u_dec        = round_sat_q8_16(beta_u * u[t])
  2. u_pre[t+1]   = sat_q8_16(u_dec + I[t])
  3. b_dec        = round_sat_q8_16(beta_b * b[t])
  4. b[t+1]       = sat_q8_16(b_dec + (s[t] << 16))      # uses previous spike s[t]
  5. v_th[t+1]    = sat_q8_16(V_0 + round_sat_q8_16(rho * b[t+1]))
  6. s[t+1]       = 1 if u_pre[t+1] >= v_th[t+1] else 0
  7. u[t+1]       = sat_q8_16(u_pre[t+1] - v_th[t+1]) if s[t+1] == 1 else u_pre[t+1]
"""

from __future__ import annotations
from dataclasses import dataclass
from .fixed_point import (
    Q8_16_MIN,
    Q8_16_MAX,
    Q8_16_SCALE,
    mul_q8_16_uq0_16,
    mul_q8_16_q4_12,
    sat_add_q8_16,
    sat_sub_q8_16,
    sat_q8_16,
)


@dataclass
class ALIFStepResult:
    spike_out: int
    membrane_out: int
    adapt_trace_out: int
    eff_threshold_out: int
    overflow_flag: int


class ALIFNeuron:
    def __init__(
        self,
        beta_u: int = 57344,      # 0.875 in UQ0.16
        beta_b: int = 57344,      # 0.875 in UQ0.16
        v_base: int = 65536,      # 1.0 in Q8.16
        rho: int = 1024,          # 0.25 in Q4.12
        membrane_init: int = 0,
        u_min: int = Q8_16_MIN,
        u_max: int = Q8_16_MAX,
    ):
        self.beta_u = int(beta_u) & 0xFFFF
        self.beta_b = int(beta_b) & 0xFFFF
        self.v_base = int(v_base)
        self.rho = int(rho)
        self.u_min = int(u_min)
        self.u_max = int(u_max)
        self.membrane, _ = sat_q8_16(int(membrane_init), self.u_min, self.u_max)
        self.adapt_trace = 0
        self.prev_spike = 0

    def reset(self, membrane_init: int = 0) -> None:
        self.membrane, _ = sat_q8_16(int(membrane_init), self.u_min, self.u_max)
        self.adapt_trace = 0
        self.prev_spike = 0

    def step(
        self,
        input_current: int,
        beta_u: int | None = None,
        beta_b: int | None = None,
        v_base: int | None = None,
        rho: int | None = None,
        clear_state: bool = False,
        membrane_init: int = 0,
    ) -> ALIFStepResult:
        if clear_state:
            self.reset(membrane_init)
            return ALIFStepResult(
                spike_out=0,
                membrane_out=self.membrane,
                adapt_trace_out=0,
                eff_threshold_out=self.v_base if v_base is None else int(v_base),
                overflow_flag=0,
            )

        bu = self.beta_u if beta_u is None else (int(beta_u) & 0xFFFF)
        bb = self.beta_b if beta_b is None else (int(beta_b) & 0xFFFF)
        v0 = self.v_base if v_base is None else int(v_base)
        rh = self.rho if rho is None else int(rho)

        u_dec, ovf1 = mul_q8_16_uq0_16(self.membrane, bu)
        u_pre, ovf2 = sat_add_q8_16(u_dec, int(input_current), self.u_min, self.u_max)

        b_dec, ovf3 = mul_q8_16_uq0_16(self.adapt_trace, bb)
        b_next, ovf4 = sat_add_q8_16(b_dec, Q8_16_SCALE if self.prev_spike else 0, 0, self.u_max)

        rho_b, ovf5 = mul_q8_16_q4_12(b_next, rh)
        v_th, ovf6 = sat_add_q8_16(v0, rho_b, self.u_min, self.u_max)

        if u_pre >= v_th:
            spike = 1
            u_next, ovf7 = sat_sub_q8_16(u_pre, v_th, self.u_min, self.u_max)
        else:
            spike = 0
            u_next = u_pre
            ovf7 = False

        self.membrane = u_next
        self.adapt_trace = b_next
        self.prev_spike = spike
        ovf = 1 if (ovf1 or ovf2 or ovf3 or ovf4 or ovf5 or ovf6 or ovf7) else 0
        return ALIFStepResult(
            spike_out=spike,
            membrane_out=self.membrane,
            adapt_trace_out=self.adapt_trace,
            eff_threshold_out=v_th,
            overflow_flag=ovf,
        )
