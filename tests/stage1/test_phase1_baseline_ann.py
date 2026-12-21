"""Fase 1 (B02) tests: ANN baseline equivalence, stride (1,2,2), causality, reproducibility.

All tests run against [SYNTHETIC_UNIT_TEST_ONLY] fixtures because the official
pretrained 3-level H-JEPA checkpoint (jepa-world-models/h-jepa) is not present locally.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.stage1.checkpoints.adapters.pretrained_hjepa_adapter import (
    convert_pretrained_hjepa_to_bundle,
)
from src.stage1.checkpoints.ann_hjepa import HJEPAANN
from src.stage1.checkpoints.loader import load_bundle
from src.stage1.checkpoints.schema import load_manifest
from src.stage1.checkpoints.validate_bundle import validate_bundle


def test_b02_adapter_roundtrip_numerical_equivalence(pretrained_like_bundle: Path, tmp_path: Path):
    """Pre-adapter vs post-adapter outputs must match within float32 tolerance."""
    manifest = load_manifest(pretrained_like_bundle / "model_manifest.yaml")
    raw_sd = load_file(str(pretrained_like_bundle / "weights.safetensors"))
    # Simulate upstream prefix naming (state_encoders.0., action_encoders.0., predictors.0.)
    prefixed_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("E"):
            prefixed_sd[f"state_encoders.{int(k[1]) - 1}.{k[3:]}"] = v
        elif k.startswith("A"):
            prefixed_sd[f"action_encoders.{int(k[1]) - 1}.{k[3:]}"] = v
        elif k.startswith("P"):
            prefixed_sd[f"predictors.{int(k[1]) - 1}.{k[3:]}"] = v

    raw_file = tmp_path / "raw_upstream.safetensors"
    save_file(prefixed_sd, str(raw_file))

    out_bundle = tmp_path / "converted_bundle"
    convert_pretrained_hjepa_to_bundle(
        raw_checkpoint_path=raw_file,
        manifest_template_path=pretrained_like_bundle / "model_manifest.yaml",
        output_bundle_dir=out_bundle,
    )
    report = validate_bundle(out_bundle)
    assert report["valid"] is True, report["errors"]

    ref_model = HJEPAANN(manifest)
    ref_model.load_state_dict(raw_sd, strict=True)
    ref_model.eval()
    loaded_model, _ = load_bundle(out_bundle, device="cpu")

    torch.manual_seed(99)
    imgs = torch.randn(2, 8, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(2, 8, manifest.action_spec.action_dim)
    with torch.no_grad():
        out_ref = ref_model(imgs, acts)
        out_got = loaded_model(imgs, acts)
    for lvl in range(3):
        assert (out_ref["z"][lvl] - out_got["z"][lvl]).abs().max().item() < 1e-6
        assert (out_ref["z_hat"][lvl] - out_got["z_hat"][lvl]).abs().max().item() < 1e-6


def test_b02_module_shapes_and_temporal_strides(pretrained_like_bundle: Path):
    model, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    B, S = 2, 12
    imgs = torch.randn(B, S, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(B, S, manifest.action_spec.action_dim)
    with torch.no_grad():
        out = model(imgs, acts)
    z1, z2, z3 = out["z"]
    a1, a2, a3 = out["a"]
    # Strides (1, 2, 2): 12 -> 6 -> 3
    assert z1.shape[1] == 12 and a1.shape[1] == 12
    assert z2.shape[1] == 6 and a2.shape[1] == 6
    assert z3.shape[1] == 3 and a3.shape[1] == 3


def test_b02_predictor_strict_causality(jetauto_like_bundle: Path):
    model, manifest = load_bundle(jetauto_like_bundle, device="cpu")
    for lvl, pred in ((1, model.P1), (2, model.P2), (3, model.P3)):
        S = min(6, pred.spec.max_seq_len)
        z = torch.randn(2, S, pred.spec.in_dim)
        a = torch.randn(2, S, pred.spec.action_dim)
        z_mut = z.clone()
        a_mut = a.clone()
        z_mut[:, 3:, :] += 10.0
        a_mut[:, 3:, :] -= 7.5
        with torch.no_grad():
            y0 = pred(z, a)
            y1 = pred(z_mut, a_mut)
        diff = (y0[:, :3, :] - y1[:, :3, :]).abs().max().item()
        assert diff == 0.0, f"P{lvl} leaked future info: diff={diff}"


def test_b02_deterministic_inference(pretrained_like_bundle: Path):
    model, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    torch.manual_seed(7)
    imgs = torch.randn(1, 8, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(1, 8, manifest.action_spec.action_dim)
    with torch.no_grad():
        r1 = model(imgs, acts)
        r2 = model(imgs, acts)
    for lvl in range(3):
        assert torch.equal(r1["z_hat"][lvl], r2["z_hat"][lvl])
