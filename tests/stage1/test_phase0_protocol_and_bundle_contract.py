"""Fase 0 (B01) tests: protocol, JSON schema, bundle validator, and zero-code-change swap."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

from src.stage1.checkpoints.adapters.pretrained_hjepa_adapter import (
    IncompatibleCheckpointError,
    PretrainedHJEPAAdapter,
)
from src.stage1.checkpoints.loader import load_bundle
from src.stage1.checkpoints.schema import REQUIRED_STRIDES, load_manifest, sha256_file
from src.stage1.checkpoints.validate_bundle import validate_bundle


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_protocol_b01_and_schema_valid():
    schema_path = REPO_ROOT / "configs/stage1/schemas/model_manifest.schema.json"
    proto_path = REPO_ROOT / "configs/stage1/protocol_b01.yaml"
    assert schema_path.exists()
    assert proto_path.exists()

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["properties"]["hierarchy"]["properties"]["temporal_strides"]["const"] == [1, 2, 2]

    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    assert proto["hierarchy"]["temporal_strides"] == [1, 2, 2]
    assert proto["hierarchy"]["total_allocations"] == 512
    assert proto["hierarchy"]["total_visual_combinations"] == 1024
    assert proto["exploration_space"]["mlp"] == "yao_spike_mlp"
    assert "active_checkpoint_bundle" in proto


def test_validate_bundle_passes_on_valid_bundle(pretrained_like_bundle: Path):
    report = validate_bundle(pretrained_like_bundle, run_smoke_test=True)
    assert report["valid"] is True, report["errors"]
    assert report["checks"]["manifest_schema"] == "PASS"
    assert report["checks"]["weights_sha256"] == "PASS"
    assert report["checks"]["canonical_keys_shapes_finite"] == "PASS"
    assert report["checks"]["forward_smoke_test"] == "PASS"
    assert report["checks"]["causality_smoke_test"] == "PASS"


def test_validate_bundle_fails_on_missing_key(pretrained_like_bundle: Path, tmp_path: Path):
    bad = tmp_path / "bad_missing_key"
    shutil.copytree(pretrained_like_bundle, bad)
    sd = load_file(str(bad / "weights.safetensors"))
    sd.pop("P1.out_proj.weight")
    save_file(sd, str(bad / "weights.safetensors"))
    m = yaml.safe_load((bad / "model_manifest.yaml").read_text(encoding="utf-8"))
    m["weights_sha256"] = sha256_file(bad / "weights.safetensors")
    (bad / "model_manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    report = validate_bundle(bad)
    assert report["valid"] is False
    assert report["checks"]["canonical_keys_shapes_finite"] == "FAIL"
    assert any("Missing canonical keys" in e for e in report["errors"])


def test_validate_bundle_fails_on_wrong_shape(pretrained_like_bundle: Path, tmp_path: Path):
    bad = tmp_path / "bad_shape"
    shutil.copytree(pretrained_like_bundle, bad)
    sd = load_file(str(bad / "weights.safetensors"))
    sd["E2.fc1.weight"] = torch.zeros(3, 3)
    save_file(sd, str(bad / "weights.safetensors"))
    m = yaml.safe_load((bad / "model_manifest.yaml").read_text(encoding="utf-8"))
    m["weights_sha256"] = sha256_file(bad / "weights.safetensors")
    (bad / "model_manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    report = validate_bundle(bad)
    assert report["valid"] is False
    assert any("Shape mismatch" in e for e in report["errors"])


def test_validate_bundle_fails_on_bad_stride(pretrained_like_bundle: Path, tmp_path: Path):
    bad = tmp_path / "bad_stride"
    shutil.copytree(pretrained_like_bundle, bad)
    m = yaml.safe_load((bad / "model_manifest.yaml").read_text(encoding="utf-8"))
    m["hierarchy"]["temporal_strides"] = [1, 3, 2]
    (bad / "model_manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    report = validate_bundle(bad)
    assert report["valid"] is False
    assert any("temporal_strides" in e for e in report["errors"])


def test_validate_bundle_fails_on_nan_weights(pretrained_like_bundle: Path, tmp_path: Path):
    bad = tmp_path / "bad_nan"
    shutil.copytree(pretrained_like_bundle, bad)
    sd = load_file(str(bad / "weights.safetensors"))
    sd["E1.out_proj.bias"][0] = float("nan")
    save_file(sd, str(bad / "weights.safetensors"))
    m = yaml.safe_load((bad / "model_manifest.yaml").read_text(encoding="utf-8"))
    m["weights_sha256"] = sha256_file(bad / "weights.safetensors")
    (bad / "model_manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    report = validate_bundle(bad)
    assert report["valid"] is False
    assert any("Non-finite" in e for e in report["errors"])


def test_zero_code_change_bundle_swap(pretrained_like_bundle: Path, jetauto_like_bundle: Path):
    """Load two completely different H-JEPA specs via the exact same loader with zero edits."""
    for bundle in (pretrained_like_bundle, jetauto_like_bundle):
        model, manifest = load_bundle(bundle, device="cpu")
        assert tuple(manifest.hierarchy.temporal_strides) == REQUIRED_STRIDES
        B, S = 2, 8
        imgs = torch.randn(B, S, manifest.input_spec.in_channels, manifest.input_spec.image_height, manifest.input_spec.image_width)
        acts = torch.randn(B, S, manifest.action_spec.action_dim)
        with torch.no_grad():
            out = model(imgs, acts)
        z1, z2, z3 = out["z"]
        p1, p2, p3 = out["z_hat"]
        assert z1.shape == (B, 8, manifest.hierarchy.latent_dims[0])
        assert z2.shape == (B, 4, manifest.hierarchy.latent_dims[1])
        assert z3.shape == (B, 2, manifest.hierarchy.latent_dims[2])
        assert p1.shape == z1.shape
        assert p2.shape == z2.shape
        assert p3.shape == z3.shape


def test_adapter_rejects_legacy_2level_prototype(pretrained_like_bundle: Path):
    manifest = load_manifest(pretrained_like_bundle / "model_manifest.yaml")
    adapter = PretrainedHJEPAAdapter()
    legacy_sd = {"macro_predictor.fc1.weight": torch.zeros(64, 47)}
    with pytest.raises(IncompatibleCheckpointError, match="legacy 2-level"):
        adapter.remap_state_dict(legacy_sd, manifest)
