"""Sub-fase 2D (B06) tests: all 8 internal Spiking Transformer combinations & causality."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import torch

from src.stage1.checkpoints.loader import load_bundle
from src.stage1.spiking_transformer import (
    CausalPredictorSNN,
    E1ViTEncoderSNN,
    MultiLRA,
    SpikeQKAttention,
    YaoMembraneShortcut,
)


ALL_8_COMBOS = list(
    itertools.product(["lif", "lnm"], ["sdsa", "qk"], ["yao_ms", "multi_lra"])
)


@pytest.mark.parametrize("neuron_type,attention_type,residual_type", ALL_8_COMBOS)
def test_all_8_internal_combos_forward_backward(
    pretrained_like_bundle: Path,
    neuron_type: str,
    attention_type: str,
    residual_type: str,
):
    _, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    e1 = E1ViTEncoderSNN(
        manifest.e1,
        manifest.input_spec,
        timesteps=2,
        visual_encoding="direct",
        neuron_type=neuron_type,
        attention_type=attention_type,
        residual_type=residual_type,
    )
    p1 = CausalPredictorSNN(
        manifest.p1,
        manifest.adaln_spec,
        timesteps=2,
        neuron_type=neuron_type,
        attention_type=attention_type,
        residual_type=residual_type,
    )
    imgs = torch.randn(1, 2, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(1, 2, manifest.p1.action_dim)

    z1 = e1(imgs)
    pred = p1(z1, acts)
    loss = pred.mean()
    loss.backward()

    assert torch.isfinite(z1).all() and torch.isfinite(pred).all()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("attention_type", ["sdsa", "qk"])
@pytest.mark.parametrize("qk_mode", ["qkta", "qkca"])
def test_predictor_snn_strict_causality(
    pretrained_like_bundle: Path, attention_type: str, qk_mode: str
):
    _, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    pred = CausalPredictorSNN(
        manifest.p1,
        manifest.adaln_spec,
        timesteps=3,
        neuron_type="lif",
        attention_type=attention_type,
        residual_type="yao_ms",
        qk_mode=qk_mode,
    )
    pred.eval()
    z = torch.randn(2, 6, manifest.p1.in_dim)
    a = torch.randn(2, 6, manifest.p1.action_dim)
    z_mut = z.clone()
    a_mut = a.clone()
    z_mut[:, 3:, :] += 8.0
    a_mut[:, 3:, :] -= 6.0
    with torch.no_grad():
        y0 = pred(z, a)
        y1 = pred(z_mut, a_mut)
    assert (y0[:, :3, :] - y1[:, :3, :]).abs().max().item() == 0.0


def test_qk_attention_has_no_v_projection():
    attn = SpikeQKAttention(embed_dim=16, num_heads=4, mode="qkta", causal=True)
    assert not hasattr(attn, "v_proj")


def test_residuals_preserve_binary_spike_outputs():
    x_sub = torch.randn(3, 2, 4, 16)
    x_id = (torch.rand(3, 2, 4, 16) > 0.5).float()

    ms = YaoMembraneShortcut(neuron_type="lif", beta=0.875, v_th=0.5)
    out_ms, _ = ms(x_sub, x_id)
    assert set(torch.unique(out_ms).tolist()).issubset({0.0, 1.0})

    lra = MultiLRA(embed_dim=16)
    out_lra, _ = lra(x_sub, x_id)
    assert set(torch.unique(out_lra).tolist()).issubset({0.0, 1.0})
