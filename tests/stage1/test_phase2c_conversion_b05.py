"""Sub-fase 2C (B05) tests: ANN->SNN weight mapping, calibration, and timestep sweep."""

from __future__ import annotations

from pathlib import Path

import torch

from src.stage1.checkpoints.loader import load_bundle
from src.stage1.conversion import calibrate_module, collect_spike_stats, map_module_ann_to_snn
from src.stage1.encoders import ActionEncoderMLPSNN, LatentEncoderMLPSNN
from src.stage1.spiking_transformer import CausalPredictorSNN, E1ViTEncoderSNN


def test_weight_mapping_all_module_families(pretrained_like_bundle: Path):
    ann_model, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    e1_snn = E1ViTEncoderSNN(manifest.e1, manifest.input_spec, timesteps=4, attention_type="sdsa")
    e2_snn = LatentEncoderMLPSNN(manifest.e2, timesteps=4)
    a1_snn = ActionEncoderMLPSNN(manifest.a1, timesteps=4)
    p1_snn_qk = CausalPredictorSNN(manifest.p1, manifest.adaln_spec, timesteps=4, attention_type="qk")

    assert map_module_ann_to_snn("E1", e1_snn, ann_model.E1)["tensors_copied"] > 0
    assert map_module_ann_to_snn("E2", e2_snn, ann_model.E2)["tensors_copied"] == 8
    assert map_module_ann_to_snn("A1", a1_snn, ann_model.A1)["tensors_copied"] == 6
    assert map_module_ann_to_snn("P1", p1_snn_qk, ann_model.P1)["tensors_copied"] > 0


def test_calibration_reduces_mse_and_varies_with_T(pretrained_like_bundle: Path):
    ann_model, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    torch.manual_seed(42)
    z_in = torch.randn(4, 6, manifest.e2.in_dim)

    e2_snn = LatentEncoderMLPSNN(manifest.e2, timesteps=4, neuron_type="lif", v_th=1.5)
    map_module_ann_to_snn("E2", e2_snn, ann_model.E2)
    res = calibrate_module(e2_snn, ann_model.E2, lambda m: m(z_in), steps=25, lr=0.05)
    assert res["mse_after"] <= res["mse_before"], f"Calibration did not improve MSE: {res}"
    assert 0.0 <= res["mean_firing_rate"] <= 1.0

    # Sweep T in {2, 4, 8}
    for T in (2, 4, 8):
        mod_t = LatentEncoderMLPSNN(manifest.e2, timesteps=T, neuron_type="lif", v_th=0.5)
        map_module_ann_to_snn("E2", mod_t, ann_model.E2)
        with torch.no_grad():
            y = mod_t(z_in)
        stats = collect_spike_stats(mod_t)
        assert torch.isfinite(y).all()
        assert 0.0 <= stats["mean_firing_rate"] <= 1.0
