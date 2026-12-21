"""
Custom Binary Spike-Driven QK Attention (Section 7.3).
Inspired by SDSA (explicitly documented as a custom binary popcount QK attention
mechanism, NOT an exact reproduction of canonical SDSA).

Exact arithmetic (matches rtl/attention/spiking_attention.sv bit-for-bit):
  - Multi-head split: D_k = D // H
  - Binary overlap:   A[h, i, j] = sum_{d=0..D_k-1} (Q[i, h*D_k+d] & K[j, h*D_k+d])
  - Causal mask:      if causal and (j > i): A[h, i, j] = 0
  - Value aggregate:  O[i, h*D_k+d] = sum_{j=0..N-1} (A[h, i, j] if V[j, h*D_k+d] else 0)
  - Normalization:    O_bar[i, h*D_k+d] = (O[i, h*D_k+d] << 12) // max(1, sum_j A[h, i, j])
    Result is in Q4.12 range [0, 4096] -> [0.0, 1.0].
"""

from __future__ import annotations


def binary_spike_attention(
    q_spikes: list[list[int]],
    k_spikes: list[list[int]],
    v_spikes: list[list[int]],
    causal: bool = False,
    num_heads: int = 1,
) -> list[list[int]]:
    """
    q_spikes, k_spikes, v_spikes: [N_tokens][D_model] binary 0/1 ints.
    Returns O_bar: [N_tokens][D_model] signed Q4.12 ints in [0, 4096].
    """
    n_tok = len(q_spikes)
    d_model = len(q_spikes[0]) if n_tok > 0 else 0
    assert d_model % num_heads == 0, f"D_model {d_model} not divisible by num_heads {num_heads}"
    d_k = d_model // num_heads

    out = [[0] * d_model for _ in range(n_tok)]

    for h in range(num_heads):
        d0 = h * d_k
        for i in range(n_tok):
            row_a = [0] * n_tok
            denom = 0
            for j in range(n_tok):
                if causal and (j > i):
                    a_ij = 0
                else:
                    a_ij = 0
                    for d in range(d_k):
                        if (q_spikes[i][d0 + d] & 1) and (k_spikes[j][d0 + d] & 1):
                            a_ij += 1
                row_a[j] = a_ij
                denom += a_ij

            eff_denom = denom if denom > 0 else 1
            for d in range(d_k):
                acc_o = 0
                for j in range(n_tok):
                    if v_spikes[j][d0 + d] & 1:
                        acc_o += row_a[j]
                out[i][d0 + d] = (acc_o << 12) // eff_denom

    return out
