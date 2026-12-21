"""Sub-fase 2B (B04) tests: visual encodings, E^(2..3)_SNN, A^(1..3)_SNN."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.stage1.checkpoints.loader import load_bundle
from src.stage1.encoders import (
    ActionEncoderMLPSNN,
    LatentEncoderMLPSNN,
    build_visual_encoder,
)
from src.stage1.spiking_transformer import E1ViTEncoderSNN


@pytest.mark.parametrize("encoding", ["direct", "rate", "ttfs"])
def test_visual_encodings_shapes_and_properties(encoding: str):
    enc = build_visual_encoder(encoding, timesteps=4, seed=42)
    x = torch.linspace(0.0, 1.0, 12).reshape(1, 3, 2, 2)
    y = enc(x)
    assert y.shape == (4, 1, 3, 2, 2)
    assert torch.isfinite(y).all()
    if encoding in ("rate", "ttfs"):
        assert set(torch.unique(y).tolist()).issubset({0.0, 1.0})
    if encoding == "ttfs":
        # Larger values fire earlier or at most once per pixel
        assert (y.sum(dim=0) <= 1.0).all()


@pytest.mark.parametrize("bundle_fixture", ["pretrained_like_bundle", "jetauto_like_bundle"])
def test_snn_encoders_match_ann_shapes_across_manifests(request, bundle_fixture: str):
    bundle_path: Path = request.getfixturevalue(bundle_fixture)
    ann_model, manifest = load_bundle(bundle_path, device="cpu")
    B, S = 2, 8
    imgs = torch.rand(B, S, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(B, S, manifest.action_spec.action_dim)

    e1_snn = E1ViTEncoderSNN(manifest.e1, manifest.input_spec, timesteps=4, visual_encoding="direct")
    e2_snn = LatentEncoderMLPSNN(manifest.e2, timesteps=4, neuron_type="lif")
    e3_snn = LatentEncoderMLPSNN(manifest.e3, timesteps=4, neuron_type="lnm", lnm_degree=2)
    a1_snn = ActionEncoderMLPSNN(manifest.a1, timesteps=4, neuron_type="lif")
    a2_snn = ActionEncoderMLPSNN(manifest.a2, timesteps=4, neuron_type="lif")
    a3_snn = ActionEncoderMLPSNN(manifest.a3, timesteps=4, neuron_type="lnm", lnm_degree=2)

    with torch.no_grad():
        z1_a, z2_a, z3_a = ann_model.encode_states(imgs)
        a1_a, a2_a, a3_a = ann_model.encode_actions(acts)
        z1_s = e1_snn(imgs)
        z2_s = e2_snn(z1_s)
        z3_s = e3_snn(z2_s)
        a1_s = a1_snn(acts)
        a2_s = a2_snn(a1_s)
        a3_s = a3_snn(a2_s)

    assert z1_s.shape == z1_a.shape
    assert z2_s.shape == z2_a.shape
    assert z3_s.shape == z3_a.shape
    assert a1_s.shape == a1_a.shape
    assert a2_s.shape == a2_a.shape
    assert a3_s.shape == a3_a.shape
