"""Softmax-free Spiking Attention mechanisms (Bab II.10, B06):
  - SDSA (Yao et al., 2023): SDSA(Q, K, V) = Q otimes SN(P_c(K otimes V))
  - SpikeQKAttention (QKFormer, Zhou et al., 2024): QKTA / QKCA with NO V projection

Both support strict causal masking (j <= i) for action-conditioned predictors P^(1..3).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..neurons import build_neuron


class SpikingSDSA(nn.Module):
    """Spike-Driven Self-Attention (Yao et al., 2023).

    For non-causal E^(1):  P_c(K otimes V) sums over all tokens.
    For causal P^(1..3):   cumulative sum along token axis so step i depends only on j <= i.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        causal: bool = False,
        qkv_bias: bool = True,
        neuron_type: str = "lif",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.causal = causal

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.sn_q = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.sn_k = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.sn_v = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.sn_attn = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.last_stats: Dict[str, float] = {}

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x_seq: [T, B, N, D] -> (out_seq [T, B, N, D], attn_vec [T, B, N, D])."""
        q, _ = self.sn_q(self.q_proj(x_seq))
        k, _ = self.sn_k(self.k_proj(x_seq))
        v, _ = self.sn_v(self.v_proj(x_seq))

        kv = k * v  # Hadamard AND on binary spikes
        if self.causal:
            # Causal column/prefix sum: token i only sees j <= i
            pc = torch.cumsum(kv, dim=2)
        else:
            pc = kv.sum(dim=2, keepdim=True).expand_as(kv)

        attn_mask, _ = self.sn_attn(pc)
        y = q * attn_mask  # Hadamard AND on binary spikes
        out = self.out_proj(y)
        with torch.no_grad():
            self.last_stats = {
                "q_rate": float(q.mean().item()),
                "k_rate": float(k.mean().item()),
                "v_rate": float(v.mean().item()),
                "attn_rate": float(attn_mask.mean().item()),
            }
        return out, attn_mask


class SpikeQKAttention(nn.Module):
    """QKFormer Spike-form Q-K Attention (Zhou et al., 2024) — NO V projection.

    Supports:
      - mode="qkta": token attention A_t = SN(sum_d Q_{:, d}), X' = A_t otimes K
      - mode="qkca": channel attention A_c = SN(sum_n Q_{n, :}), X' = A_c otimes K

    For causal P^(1..3), QKCA uses causal prefix sum along token axis n so step i depends
    only on j <= i. QKTA is inherently per-token (diagonal) so always causal.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mode: str = "qkta",
        causal: bool = False,
        qkv_bias: bool = True,
        neuron_type: str = "lif",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        if mode not in ("qkta", "qkca"):
            raise ValueError(f"mode must be 'qkta' or 'qkca', got {mode!r}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mode = mode
        self.causal = causal

        # Note: NO v_proj matrix per Zhou et al. (2024) & Bab II.10!
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.sn_q = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.sn_k = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.sn_attn = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)
        self.last_stats: Dict[str, float] = {}

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x_seq: [T, B, N, D] -> (out_seq [T, B, N, D], attn_vec)."""
        q, _ = self.sn_q(self.q_proj(x_seq))
        k, _ = self.sn_k(self.k_proj(x_seq))

        if self.mode == "qkta":
            # Sum over feature dim D -> [T, B, N, 1] (inherently causal per token)
            q_sum = q.sum(dim=-1, keepdim=True)
            a_vec, _ = self.sn_attn(q_sum)
        else:
            # QKCA: sum over token dim N (causal prefix sum when causal=True)
            if self.causal:
                q_sum = torch.cumsum(q, dim=2)
            else:
                q_sum = q.sum(dim=2, keepdim=True).expand_as(q)
            a_vec, _ = self.sn_attn(q_sum)

        y = a_vec * k  # Hadamard AND on binary spikes
        out = self.out_proj(y)
        with torch.no_grad():
            self.last_stats = {
                "q_rate": float(q.mean().item()),
                "k_rate": float(k.mean().item()),
                "attn_rate": float(a_vec.mean().item()),
            }
        return out, a_vec


def build_spiking_attention(
    attention_type: str,
    embed_dim: int,
    num_heads: int,
    causal: bool = False,
    qkv_bias: bool = True,
    neuron_type: str = "lif",
    beta: float = 0.875,
    v_th: float = 1.0,
    lnm_degree: int = 2,
    qk_mode: str = "qkta",
) -> nn.Module:
    if attention_type == "sdsa":
        return SpikingSDSA(
            embed_dim=embed_dim,
            num_heads=num_heads,
            causal=causal,
            qkv_bias=qkv_bias,
            neuron_type=neuron_type,
            beta=beta,
            v_th=v_th,
            lnm_degree=lnm_degree,
        )
    if attention_type == "qk":
        return SpikeQKAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mode=qk_mode,
            causal=causal,
            qkv_bias=qkv_bias,
            neuron_type=neuron_type,
            beta=beta,
            v_th=v_th,
            lnm_degree=lnm_degree,
        )
    raise ValueError(f"Unsupported attention_type {attention_type!r}; expected 'sdsa' or 'qk'.")
