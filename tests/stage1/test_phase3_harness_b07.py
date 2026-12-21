"""Fase 3 (B07) tests: 512/1024 enumeration, hybrid boundaries, and end-to-end bundle swap."""

from __future__ import annotations

from pathlib import Path

import torch

from src.stage1.checkpoints.loader import load_bundle
from src.stage1.harness.run_stage1 import run_stage1_pipeline
from src.stage1.hybrid_model import (
    HybridConfig,
    HybridHJEPA,
    enumerate_allocations,
    enumerate_visual_configurations,
)


def test_enumeration_exact_512_and_1024():
    allocs = enumerate_allocations()
    assert len(allocs) == 512
    assert len(set(allocs)) == 512

    vis_cfgs = enumerate_visual_configurations()
    assert len(vis_cfgs) == 1024
    assert len(set(vis_cfgs)) == 1024


def test_hybrid_cross_boundary_all_ann_all_snn_and_mixed(pretrained_like_bundle: Path):
    ann_model, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    imgs = torch.rand(1, 8, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(1, 8, manifest.action_spec.action_dim)

    with torch.no_grad():
        ann_ref = ann_model(imgs, acts)

    for mask in (
        (0, 0, 0, 0, 0, 0, 0, 0, 0),  # All-ANN
        (1, 1, 1, 1, 1, 1, 1, 1, 1),  # All-SNN
        (0, 1, 0, 1, 0, 1, 1, 0, 1),  # Mixed hybrid
    ):
        cfg = HybridConfig(module_mask=mask, timesteps=2)
        h = HybridHJEPA(ann_model, manifest, cfg, copy_weights=True)
        h.eval()
        with torch.no_grad():
            out = h(imgs, acts)
        for lvl in range(3):
            assert out["z_hat"][lvl].shape == ann_ref["z_hat"][lvl].shape
            assert torch.isfinite(out["z_hat"][lvl]).all()
        if mask == (0, 0, 0, 0, 0, 0, 0, 0, 0):
            # All-ANN must match reference exactly
            for lvl in range(3):
                assert (out["z_hat"][lvl] - ann_ref["z_hat"][lvl]).abs().max().item() < 1e-6


def test_end_to_end_zero_code_change_harness_swap(
    pretrained_like_bundle: Path, jetauto_like_bundle: Path, tmp_path: Path
):
    """Run mini harness on two different bundles using ONLY --checkpoint-bundle swap."""
    res_root = tmp_path / "results"
    s1 = run_stage1_pipeline(
        checkpoint_bundle=pretrained_like_bundle,
        max_allocations=4,
        dry_run=True,
        results_root=res_root,
    )
    s2 = run_stage1_pipeline(
        checkpoint_bundle=jetauto_like_bundle,
        max_allocations=4,
        dry_run=True,
        results_root=res_root,
    )

    assert s1["source_tag"] == "synthetic_pretrained_like"
    assert s2["source_tag"] == "synthetic_karol_jetauto_like"
    assert Path(s1["csv_path"]).exists()
    assert Path(s2["csv_path"]).exists()
    assert s1["out_dir"] != s2["out_dir"]
