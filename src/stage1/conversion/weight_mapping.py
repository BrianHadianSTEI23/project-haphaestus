"""Generic canonical ANN-to-SNN weight mapping for all 9 H-JEPA modules (B05)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def copy_linear_weights(dst: nn.Linear, src: nn.Linear) -> int:
    if dst.weight.shape != src.weight.shape:
        raise ValueError(f"Weight shape mismatch: dst {dst.weight.shape} vs src {src.weight.shape}")
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        copied = 1
        if dst.bias is not None and src.bias is not None:
            dst.bias.copy_(src.bias)
            copied += 1
    return copied


def copy_norm_weights(dst: nn.LayerNorm, src: nn.LayerNorm) -> int:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        dst.bias.copy_(src.bias)
    return 2


def map_latent_encoder_ann_to_snn(snn_mod: nn.Module, ann_mod: nn.Module) -> Dict[str, int]:
    copied = 0
    copied += copy_norm_weights(snn_mod.in_norm, ann_mod.in_norm)
    copied += copy_linear_weights(snn_mod.fc1, ann_mod.fc1)
    copied += copy_linear_weights(snn_mod.fc2, ann_mod.fc2)
    copied += copy_norm_weights(snn_mod.out_norm, ann_mod.out_norm)
    return {"tensors_copied": copied}


def map_action_encoder_ann_to_snn(snn_mod: nn.Module, ann_mod: nn.Module) -> Dict[str, int]:
    copied = 0
    copied += copy_linear_weights(snn_mod.fc1, ann_mod.fc1)
    copied += copy_linear_weights(snn_mod.fc2, ann_mod.fc2)
    copied += copy_norm_weights(snn_mod.out_norm, ann_mod.out_norm)
    return {"tensors_copied": copied}


def _map_transformer_block(snn_blk: nn.Module, ann_blk: nn.Module) -> int:
    copied = 0
    copied += copy_norm_weights(snn_blk.norm1, ann_blk.norm1)
    copied += copy_linear_weights(snn_blk.attn.q_proj, ann_blk.attn.q_proj)
    copied += copy_linear_weights(snn_blk.attn.k_proj, ann_blk.attn.k_proj)
    if hasattr(snn_blk.attn, "v_proj"):
        copied += copy_linear_weights(snn_blk.attn.v_proj, ann_blk.attn.v_proj)
    copied += copy_linear_weights(snn_blk.attn.out_proj, ann_blk.attn.out_proj)
    copied += copy_norm_weights(snn_blk.norm2, ann_blk.norm2)
    copied += copy_linear_weights(snn_blk.mlp.fc1, ann_blk.mlp.fc1)
    copied += copy_linear_weights(snn_blk.mlp.fc2, ann_blk.mlp.fc2)
    return copied


def map_e1_ann_to_snn(snn_mod: nn.Module, ann_mod: nn.Module) -> Dict[str, int]:
    copied = 0
    with torch.no_grad():
        snn_mod.patch_proj.weight.copy_(ann_mod.patch_embed.proj.weight)
        snn_mod.patch_proj.bias.copy_(ann_mod.patch_embed.proj.bias)
        copied += 2
        if snn_mod.cls_token is not None and ann_mod.cls_token is not None:
            snn_mod.cls_token.copy_(ann_mod.cls_token)
            copied += 1
        snn_mod.pos_embed.copy_(ann_mod.pos_embed)
        copied += 1
    for sb, ab in zip(snn_mod.blocks, ann_mod.blocks):
        copied += _map_transformer_block(sb, ab)
    copied += copy_norm_weights(snn_mod.norm, ann_mod.norm)
    copied += copy_linear_weights(snn_mod.out_proj, ann_mod.out_proj)
    return {"tensors_copied": copied}


def map_predictor_ann_to_snn(snn_mod: nn.Module, ann_mod: nn.Module) -> Dict[str, int]:
    copied = 0
    copied += copy_linear_weights(snn_mod.in_proj, ann_mod.in_proj)
    with torch.no_grad():
        snn_mod.pos_embed.copy_(ann_mod.pos_embed)
        copied += 1
    copied += copy_linear_weights(snn_mod.action_proj, ann_mod.action_proj)
    for sb, ab in zip(snn_mod.blocks, ann_mod.blocks):
        copied += _map_transformer_block(sb, ab)
    copied += copy_norm_weights(snn_mod.norm, ann_mod.norm)
    copied += copy_linear_weights(snn_mod.out_proj, ann_mod.out_proj)
    return {"tensors_copied": copied}


def map_module_ann_to_snn(name: str, snn_mod: nn.Module, ann_mod: nn.Module) -> Dict[str, int]:
    if name == "E1":
        return map_e1_ann_to_snn(snn_mod, ann_mod)
    if name in ("E2", "E3"):
        return map_latent_encoder_ann_to_snn(snn_mod, ann_mod)
    if name in ("A1", "A2", "A3"):
        return map_action_encoder_ann_to_snn(snn_mod, ann_mod)
    if name in ("P1", "P2", "P3"):
        return map_predictor_ann_to_snn(snn_mod, ann_mod)
    raise ValueError(f"Unknown module name: {name}")
