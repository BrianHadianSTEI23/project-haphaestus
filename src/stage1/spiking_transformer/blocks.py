"""Modular Spiking Transformer blocks and full E^(1)_SNN / P^(l)_SNN assemblies (B06).

Supports all 2 x 2 x 2 = 8 internal SNN combinations with fixed Yao MLP:
  - neuron_type:   {'lif', 'lnm'}
  - attention_type:{'sdsa', 'qk'}
  - residual_type: {'yao_ms', 'multi_lra'}
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..checkpoints.schema import AdaLNSpec, E1ModuleSpec, InputSpec, PredictorSpec
from ..encoders.visual_encoding import build_visual_encoder
from ..neurons import build_neuron
from .attention import build_spiking_attention
from .mlp import YaoSpikeMLP
from .residual import build_residual


class SpikingTransformerBlock(nn.Module):
    """Single Spiking Transformer block (non-causal for E1, causal for P1..P3)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        causal: bool = False,
        qkv_bias: bool = True,
        norm_eps: float = 1e-6,
        neuron_type: str = "lif",
        attention_type: str = "sdsa",
        residual_type: str = "yao_ms",
        qk_mode: str = "qkta",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.residual_type = residual_type
        self.norm1 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.attn = build_spiking_attention(
            attention_type=attention_type,
            embed_dim=embed_dim,
            num_heads=num_heads,
            causal=causal,
            qkv_bias=qkv_bias,
            neuron_type=neuron_type,
            beta=beta,
            v_th=v_th,
            lnm_degree=lnm_degree,
            qk_mode=qk_mode,
        )
        self.res1 = build_residual(
            residual_type=residual_type,
            embed_dim=embed_dim,
            neuron_type=neuron_type,
            beta=beta,
            v_th=v_th,
            lnm_degree=lnm_degree,
        )
        self.norm2 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.mlp = YaoSpikeMLP(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            neuron_type=neuron_type,
            beta=beta,
            v_th=v_th,
            lnm_degree=lnm_degree,
            norm_eps=norm_eps,
        )
        self.res2 = build_residual(
            residual_type=residual_type,
            embed_dim=embed_dim,
            neuron_type=neuron_type,
            beta=beta,
            v_th=v_th,
            lnm_degree=lnm_degree,
        )

    def forward(
        self, x_seq: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_vec = self.attn(self.norm1(x_seq))
        s1, _ = self.res1(attn_out, x_seq)
        mlp_out = self.mlp(self.norm2(s1))
        s2, _ = self.res2(mlp_out, s1)
        return s2, attn_vec if return_attn else None


class E1ViTEncoderSNN(nn.Module):
    """Spiking visual encoder E^(1)_SNN (Gambar B.1) with configurable visual encoding."""

    def __init__(
        self,
        spec: E1ModuleSpec,
        input_spec: InputSpec,
        timesteps: int = 4,
        visual_encoding: str = "direct",
        neuron_type: str = "lif",
        attention_type: str = "sdsa",
        residual_type: str = "yao_ms",
        qk_mode: str = "qkta",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.spec = spec
        self.input_spec = input_spec
        self.timesteps = int(timesteps)
        self.visual_encoding_name = visual_encoding
        self.visual_encoder = build_visual_encoder(visual_encoding, timesteps=timesteps)

        self.patch_proj = nn.Conv2d(
            input_spec.in_channels, spec.embed_dim, kernel_size=spec.patch_size, stride=spec.patch_size
        )
        n_patches = (input_spec.image_height // spec.patch_size) * (input_spec.image_width // spec.patch_size)
        seq_len = n_patches + (1 if spec.use_cls_token else 0)
        if spec.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, spec.embed_dim))
        else:
            self.register_parameter("cls_token", None)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, spec.embed_dim))
        self.sn_embed = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)

        self.blocks = nn.ModuleList(
            [
                SpikingTransformerBlock(
                    embed_dim=spec.embed_dim,
                    num_heads=spec.num_heads,
                    mlp_ratio=spec.mlp_ratio,
                    causal=False,
                    qkv_bias=spec.qkv_bias,
                    norm_eps=spec.norm_eps,
                    neuron_type=neuron_type,
                    attention_type=attention_type,
                    residual_type=residual_type,
                    qk_mode=qk_mode,
                    beta=beta,
                    v_th=v_th,
                    lnm_degree=lnm_degree,
                )
                for _ in range(spec.num_blocks)
            ]
        )
        self.norm = nn.LayerNorm(spec.embed_dim, eps=spec.norm_eps)
        self.out_proj = nn.Linear(spec.embed_dim, spec.out_dim)
        self.readout_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.last_stats: Dict[str, float] = {}

    def forward(
        self, images: torch.Tensor, return_intermediates: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, object]]:
        has_time = images.dim() == 5
        if has_time:
            B, S, C, H, W = images.shape
            x = images.reshape(B * S, C, H, W)
        else:
            B = images.shape[0]
            S = 1
            x = images

        # Encode visual input over T simulation steps: [T, B*S, C, H, W]
        x_t = self.visual_encoder(x)
        T, N_bs = x_t.shape[0], x_t.shape[1]
        tok_seq = self.patch_proj(x_t.reshape(T * N_bs, C, x.shape[-2], x.shape[-1]))
        tok_seq = tok_seq.flatten(2).transpose(1, 2).reshape(T, N_bs, -1, self.spec.embed_dim)

        if self.cls_token is not None:
            cls = self.cls_token.unsqueeze(0).expand(T, N_bs, -1, -1)
            tok_seq = torch.cat([cls, tok_seq], dim=2)
        tok_seq = tok_seq + self.pos_embed.unsqueeze(0)
        tok_seq, _ = self.sn_embed(tok_seq)

        attns: List[torch.Tensor] = []
        block_feats: List[torch.Tensor] = []
        for blk in self.blocks:
            tok_seq, attn = blk(tok_seq, return_attn=return_intermediates)
            if return_intermediates:
                block_feats.append(tok_seq.mean(dim=0))
                if attn is not None:
                    attns.append(attn)

        with torch.no_grad():
            self.last_stats = {"firing_rate": float(tok_seq.mean().item())}

        # Continuous latent readout across T timesteps
        tok_mean = self.norm(tok_seq.mean(dim=0))
        pooled = tok_mean[:, 0] if self.cls_token is not None else tok_mean.mean(dim=1)
        z = self.out_proj(pooled) * self.readout_scale
        if has_time:
            z = z.reshape(B, S, -1)
        if return_intermediates:
            return z, {"block_feats": block_feats, "attns": attns}
        return z


class CausalPredictorSNN(nn.Module):
    """Action-conditioned causal Spiking Transformer predictor P^(l)_SNN (Gambar B.4)."""

    def __init__(
        self,
        spec: PredictorSpec,
        adaln_spec: AdaLNSpec,
        timesteps: int = 4,
        neuron_type: str = "lif",
        attention_type: str = "sdsa",
        residual_type: str = "yao_ms",
        qk_mode: str = "qkta",
        beta: float = 0.875,
        v_th: float = 1.0,
        lnm_degree: int = 2,
    ):
        super().__init__()
        self.spec = spec
        self.adaln_spec = adaln_spec
        self.timesteps = int(timesteps)
        self.in_proj = nn.Linear(spec.in_dim, spec.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, spec.max_seq_len, spec.embed_dim))
        self.action_proj = nn.Linear(spec.action_dim, spec.embed_dim)
        self.sn_in = build_neuron(neuron_type, beta=beta, v_th=v_th, lnm_degree=lnm_degree)

        self.blocks = nn.ModuleList(
            [
                SpikingTransformerBlock(
                    embed_dim=spec.embed_dim,
                    num_heads=spec.num_heads,
                    mlp_ratio=spec.mlp_ratio,
                    causal=True,  # Strictly causal j <= i for all predictors
                    qkv_bias=spec.qkv_bias,
                    norm_eps=spec.norm_eps,
                    neuron_type=neuron_type,
                    attention_type=attention_type,
                    residual_type=residual_type,
                    qk_mode=qk_mode,
                    beta=beta,
                    v_th=v_th,
                    lnm_degree=lnm_degree,
                )
                for _ in range(spec.num_blocks)
            ]
        )
        self.norm = nn.LayerNorm(spec.embed_dim, eps=spec.norm_eps)
        self.out_proj = nn.Linear(spec.embed_dim, spec.out_dim)
        self.readout_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.last_stats: Dict[str, float] = {}

    def forward(
        self,
        z_seq: torch.Tensor,
        a_seq: torch.Tensor,
        return_intermediates: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, object]]:
        B, S, _ = z_seq.shape
        if S > self.spec.max_seq_len:
            raise ValueError(f"Sequence length {S} exceeds predictor max_seq_len {self.spec.max_seq_len}")
        if a_seq.shape[1] != S:
            raise ValueError(f"z_seq len ({S}) must match a_seq len ({a_seq.shape[1]})")

        # Fuse latent state and action conditioning causally at each token step i
        x = self.in_proj(z_seq) + self.action_proj(a_seq) + self.pos_embed[:, :S, :]
        x_seq = x.unsqueeze(0).expand(self.timesteps, B, S, self.spec.embed_dim).contiguous()
        x_seq, _ = self.sn_in(x_seq)

        attns: List[torch.Tensor] = []
        block_feats: List[torch.Tensor] = []
        for blk in self.blocks:
            x_seq, attn = blk(x_seq, return_attn=return_intermediates)
            if return_intermediates:
                block_feats.append(x_seq.mean(dim=0))
                if attn is not None:
                    attns.append(attn)

        with torch.no_grad():
            self.last_stats = {"firing_rate": float(x_seq.mean().item())}

        out = self.out_proj(self.norm(x_seq.mean(dim=0))) * self.readout_scale
        if return_intermediates:
            return out, {"block_feats": block_feats, "attns": attns}
        return out
