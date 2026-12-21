"""Fase 6B (B12) tests: freezing selected model & exact reload reproduction."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from src.stage1.checkpoints.loader import load_bundle
from src.stage1.freeze import freeze_stage1_model
from src.stage1.hybrid_model import HybridConfig, HybridHJEPA


def test_freeze_and_reload_reproduces_inference(pretrained_like_bundle: Path, tmp_path: Path):
    ann_model, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    cfg = HybridConfig(
        module_mask=(0, 1, 1, 0, 1, 1, 1, 0, 0),
        neuron_type="lnm",
        lnm_degree=2,
        attention_type="qk",
        qk_mode="qkta",
        residual_type="multi_lra",
        timesteps=2,
    )
    model = HybridHJEPA(ann_model, manifest, cfg, copy_weights=True)
    model.eval()

    imgs = torch.rand(1, 8, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(1, 8, manifest.action_spec.action_dim)
    with torch.no_grad():
        ref_out = model(imgs, acts)

    out_dir = tmp_path / "frozen_stage1_model"
    rows = [{"config": cfg.mask_bits, "eps_pred_aggregate": 0.0, "mean_firing_rate": 0.1}]
    freeze_stage1_model(
        model,
        out_dir=out_dir,
        source_bundle_sha256=manifest.weights_sha256,
        comparison_rows=rows,
    )

    fcfg = yaml.safe_load((out_dir / "frozen_config.yaml").read_text(encoding="utf-8"))
    assert fcfg["temporal_strides"] == [1, 2, 2]
    assert fcfg["stage2_b13_readiness_checklist"]["weights_frozen"] is True
    assert fcfg["stage2_b13_readiness_checklist"]["lnm_coeffs_frozen"] is True
    assert len(fcfg["frozen_lnm_coefficients"]) > 0
    assert (out_dir / "final_comparison_table.csv").exists()
    assert (out_dir / "final_comparison_table.md").exists()

    # Reload weights into a fresh instance and verify exact reproduction
    reloaded = HybridHJEPA(ann_model, manifest, cfg, copy_weights=False)
    reloaded.load_state_dict(load_file(str(out_dir / "frozen_weights.safetensors")), strict=True)
    reloaded.eval()
    with torch.no_grad():
        got_out = reloaded(imgs, acts)
    for lvl in range(3):
        assert torch.equal(ref_out["z_hat"][lvl], got_out["z_hat"][lvl])
