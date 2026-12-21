"""Manifest-driven 3-level ANN H-JEPA reference model.

Exposes all nine target modules required by Stage I (Bab I.4, II.3, II.5, Lampiran B.1–B.4):
  - State encoders: E1 (ViT over monocular RGB), E2, E3 (compositional MLP, stride s2=s3=2)
  - Action encoders: A1 (primitive actions), A2, A3 (causal interval aggregation, stride 1,2,2)
  - Action-conditioned causal predictors: P1, P2, P3 (Transformer with AdaLN and mask j <= i)

Every dimension, depth, head count, patch size, window size, and stride is read dynamically
from `BundleManifest` so that switching bundles requires zero code changes.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import (
    ActionEncoderSpec,
    AdaLNSpec,
    BundleManifest,
    E1ModuleSpec,
    InputSpec,
    LatentEncoderSpec,
    PredictorSpec,
)


def _get_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


class MultiHeadAttentionANN(nn.Module):
    """Standard scaled dot-product multi-head self-attention with optional causal mask."""

    def __init__(self, embed_dim: int, num_heads: int, qkv_bias: bool = True, causal: bool = False):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.causal:
            mask = torch.triu(
                torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)
        return out, attn if return_attn else None


class FeedForwardANN(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float):
        super().__init__()
        hidden = int(round(embed_dim * mlp_ratio))
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ViTBlockANN(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, norm_eps: float, qkv_bias: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.attn = MultiHeadAttentionANN(embed_dim, num_heads, qkv_bias=qkv_bias, causal=False)
        self.norm2 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.mlp = FeedForwardANN(embed_dim, mlp_ratio)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        attn_out, attn = self.attn(self.norm1(x), return_attn=return_attn)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, N, D]
        return self.proj(x).flatten(2).transpose(1, 2)


class E1ViTEncoderANN(nn.Module):
    """Level-1 visual encoder E^(1) (ViT over monocular RGB)."""

    def __init__(self, spec: E1ModuleSpec, input_spec: InputSpec):
        super().__init__()
        self.spec = spec
        self.input_spec = input_spec
        self.patch_embed = PatchEmbed(input_spec.in_channels, spec.embed_dim, spec.patch_size)
        n_patches = (input_spec.image_height // spec.patch_size) * (input_spec.image_width // spec.patch_size)
        seq_len = n_patches + (1 if spec.use_cls_token else 0)
        if spec.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, spec.embed_dim))
        else:
            self.register_parameter("cls_token", None)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, spec.embed_dim))
        self.blocks = nn.ModuleList(
            [
                ViTBlockANN(spec.embed_dim, spec.num_heads, spec.mlp_ratio, spec.norm_eps, spec.qkv_bias)
                for _ in range(spec.num_blocks)
            ]
        )
        self.norm = nn.LayerNorm(spec.embed_dim, eps=spec.norm_eps)
        self.out_proj = nn.Linear(spec.embed_dim, spec.out_dim)

    def forward(
        self, images: torch.Tensor, return_intermediates: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, object]]:
        """Accepts [B, C, H, W] or [B, S, C, H, W] RGB tensor."""
        has_time = images.dim() == 5
        if has_time:
            B, S, C, H, W = images.shape
            x = images.reshape(B * S, C, H, W)
        else:
            B = images.shape[0]
            S = 1
            x = images

        tokens = self.patch_embed(x)
        if self.cls_token is not None:
            cls = self.cls_token.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed

        attns: List[torch.Tensor] = []
        block_feats: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, attn = blk(tokens, return_attn=return_intermediates)
            if return_intermediates:
                block_feats.append(tokens)
                if attn is not None:
                    attns.append(attn)

        tokens = self.norm(tokens)
        pooled = tokens[:, 0] if self.cls_token is not None else tokens.mean(dim=1)
        z = self.out_proj(pooled)
        if has_time:
            z = z.reshape(B, S, -1)
        if return_intermediates:
            return z, {"block_feats": block_feats, "attns": attns}
        return z


class LatentEncoderMLPANN(nn.Module):
    """Higher-level state encoder E^(2), E^(3) operating on windows of z^(l-1) with stride s_l."""

    def __init__(self, spec: LatentEncoderSpec):
        super().__init__()
        self.spec = spec
        self.in_norm = nn.LayerNorm(spec.in_dim, eps=spec.norm_eps)
        self.fc1 = nn.Linear(spec.in_dim, spec.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(spec.hidden_dim, spec.out_dim)
        self.out_norm = nn.LayerNorm(spec.out_dim, eps=spec.norm_eps)

    def _encode_vec(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.in_norm(x)))
        return self.out_norm(self.fc2(h))

    def forward(self, z_prev: torch.Tensor) -> torch.Tensor:
        """Accepts [B, S, D_prev] and produces [B, S_out, D_out] with window & stride."""
        if z_prev.dim() == 2:
            return self._encode_vec(z_prev)
        B, S, D = z_prev.shape
        w = self.spec.window_size
        stride = self.spec.stride
        if S < w:
            raise ValueError(f"Sequence length {S} < window_size {w}")
        windows = []
        for start in range(0, S - w + 1, stride):
            win = z_prev[:, start : start + w, :].reshape(B, w * D)
            windows.append(win)
        stacked = torch.stack(windows, dim=1)  # [B, S_out, w * D]
        return self._encode_vec(stacked)


class ActionEncoderMLPANN(nn.Module):
    """Action encoder A^(1), A^(2), A^(3) with causal interval aggregation."""

    def __init__(self, spec: ActionEncoderSpec):
        super().__init__()
        self.spec = spec
        self.fc1 = nn.Linear(spec.in_dim, spec.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(spec.hidden_dim, spec.out_dim)
        self.out_norm = nn.LayerNorm(spec.out_dim, eps=spec.norm_eps)

    def _encode_vec(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        return self.out_norm(self.fc2(h))

    def forward(self, actions: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Accepts [B, S, D_in] and aggregates interval_size with stride & offset."""
        if actions.dim() == 2:
            return self._encode_vec(actions)
        B, S, D = actions.shape
        interval = self.spec.interval_size
        stride = self.spec.stride
        if interval == 1 and stride == 1 and offset == 0:
            return self._encode_vec(actions)
        if S - offset < interval:
            raise ValueError(f"Action seq len {S} with offset {offset} < interval_size {interval}")
        chunks = []
        for start in range(offset, S - interval + 1, stride):
            chunk = actions[:, start : start + interval, :].reshape(B, interval * D)
            chunks.append(chunk)
        stacked = torch.stack(chunks, dim=1)
        return self._encode_vec(stacked)


class AdaLNModulation(nn.Module):
    def __init__(self, embed_dim: int, modulation_outputs: int, activation: str = "silu"):
        super().__init__()
        self.act = _get_activation(activation)
        self.linear = nn.Linear(embed_dim, modulation_outputs * embed_dim)
        self.modulation_outputs = modulation_outputs

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return self.linear(self.act(cond)).chunk(self.modulation_outputs, dim=-1)


class PredictorBlockANN(nn.Module):
    """Causal Transformer block with optional AdaLN action conditioning."""

    def __init__(self, spec: PredictorSpec, adaln_spec: AdaLNSpec):
        super().__init__()
        self.adaln_enabled = adaln_spec.enabled
        self.norm1 = nn.LayerNorm(spec.embed_dim, eps=spec.norm_eps)
        self.norm2 = nn.LayerNorm(spec.embed_dim, eps=spec.norm_eps)
        if adaln_spec.enabled:
            self.adaln = AdaLNModulation(
                spec.embed_dim, adaln_spec.modulation_outputs, adaln_spec.cond_activation
            )
        else:
            self.adaln = None
        self.attn = MultiHeadAttentionANN(
            spec.embed_dim, spec.num_heads, qkv_bias=spec.qkv_bias, causal=True
        )
        self.mlp = FeedForwardANN(spec.embed_dim, spec.mlp_ratio)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.adaln is not None:
            mods = self.adaln(cond)
            if len(mods) == 6:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
            else:
                shift_msa, scale_msa, shift_mlp, scale_mlp = mods
                gate_msa = torch.ones_like(shift_msa)
                gate_mlp = torch.ones_like(shift_mlp)
            h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
            attn_out, attn = self.attn(h1, return_attn=return_attn)
            x = x + gate_msa * attn_out
            h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
            x = x + gate_mlp * self.mlp(h2)
        else:
            attn_out, attn = self.attn(self.norm1(x), return_attn=return_attn)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
        return x, attn


class CausalPredictorANN(nn.Module):
    """Action-conditioned causal Transformer predictor P^(l)."""

    def __init__(self, spec: PredictorSpec, adaln_spec: AdaLNSpec):
        super().__init__()
        self.spec = spec
        self.adaln_spec = adaln_spec
        self.in_proj = nn.Linear(spec.in_dim, spec.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, spec.max_seq_len, spec.embed_dim))
        self.action_proj = nn.Linear(spec.action_dim, spec.embed_dim)
        self.blocks = nn.ModuleList(
            [PredictorBlockANN(spec, adaln_spec) for _ in range(spec.num_blocks)]
        )
        self.norm = nn.LayerNorm(spec.embed_dim, eps=spec.norm_eps)
        self.out_proj = nn.Linear(spec.embed_dim, spec.out_dim)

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

        x = self.in_proj(z_seq) + self.pos_embed[:, :S, :]
        cond = self.action_proj(a_seq)

        attns: List[torch.Tensor] = []
        block_feats: List[torch.Tensor] = []
        for blk in self.blocks:
            x, attn = blk(x, cond, return_attn=return_intermediates)
            if return_intermediates:
                block_feats.append(x)
                if attn is not None:
                    attns.append(attn)

        out = self.out_proj(self.norm(x))
        if return_intermediates:
            return out, {"block_feats": block_feats, "attns": attns}
        return out


class HJEPAANN(nn.Module):
    """Complete 3-level ANN H-JEPA with canonical module attributes."""

    def __init__(self, manifest: BundleManifest):
        super().__init__()
        self.manifest = manifest
        self.E1 = E1ViTEncoderANN(manifest.e1, manifest.input_spec)
        self.E2 = LatentEncoderMLPANN(manifest.e2)
        self.E3 = LatentEncoderMLPANN(manifest.e3)
        self.A1 = ActionEncoderMLPANN(manifest.a1)
        self.A2 = ActionEncoderMLPANN(manifest.a2)
        self.A3 = ActionEncoderMLPANN(manifest.a3)
        self.P1 = CausalPredictorANN(manifest.p1, manifest.adaln_spec)
        self.P2 = CausalPredictorANN(manifest.p2, manifest.adaln_spec)
        self.P3 = CausalPredictorANN(manifest.p3, manifest.adaln_spec)

    def get_module(self, name: str) -> nn.Module:
        return getattr(self, name)

    def encode_states(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """images: [B, S, C, H, W] -> (z1, z2, z3)."""
        z1 = self.E1(images)
        z2 = self.E2(z1)
        z3 = self.E3(z2)
        return z1, z2, z3

    def encode_actions(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """actions: [B, S, action_dim] -> (a1, a2, a3)."""
        offs = self.manifest.hierarchy.action_offsets
        a1 = self.A1(actions, offset=offs[0])
        a2 = self.A2(a1, offset=offs[1])
        a3 = self.A3(a2, offset=offs[2])
        return a1, a2, a3

    def forward(
        self,
        images: torch.Tensor,
        actions: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Dict[str, object]:
        z1, z2, z3 = self.encode_states(images)
        a1, a2, a3 = self.encode_actions(actions)

        # Align lengths between z^(l) and a^(l) causally
        def _align_predict(pred_mod, z, a):
            n = min(z.shape[1], a.shape[1])
            return pred_mod(z[:, :n], a[:, :n], return_intermediates=return_intermediates)

        if return_intermediates:
            p1, i1 = _align_predict(self.P1, z1, a1)
            p2, i2 = _align_predict(self.P2, z2, a2)
            p3, i3 = _align_predict(self.P3, z3, a3)
            return {
                "z": (z1, z2, z3),
                "a": (a1, a2, a3),
                "z_hat": (p1, p2, p3),
                "intermediates": {"P1": i1, "P2": i2, "P3": i3},
            }
        p1 = _align_predict(self.P1, z1, a1)
        p2 = _align_predict(self.P2, z2, a2)
        p3 = _align_predict(self.P3, z3, a3)
        return {"z": (z1, z2, z3), "a": (a1, a2, a3), "z_hat": (p1, p2, p3)}
