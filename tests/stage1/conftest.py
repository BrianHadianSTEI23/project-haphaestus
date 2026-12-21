"""Shared [SYNTHETIC_UNIT_TEST_ONLY] fixtures for Stage I tests.

These fixtures create tiny synthetic H-JEPA checkpoint bundles solely to test
code correctness, schema validation, conversion, causality, and zero-code-change
bundle swapping. They are NOT pretrained H-JEPA weights and must NEVER be reported
as empirical experiment results.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import torch
import yaml
from safetensors.torch import save_file

from src.stage1.checkpoints.ann_hjepa import HJEPAANN
from src.stage1.checkpoints.schema import (
    BundleManifest,
    expected_canonical_keys,
    load_manifest,
    sha256_file,
)


def make_synthetic_manifest_dict(
    source_tag: str,
    image_height: int,
    image_width: int,
    patch_size: int,
    e1_embed: int,
    e1_blocks: int,
    e1_heads: int,
    latent_dim: int,
    action_dim: int,
    action_names: list[str],
    action_embed: int,
    pred_embed: int,
    pred_blocks: int,
    pred_heads: int,
    window_sizes: list[int] | None = None,
    adaln_outputs: int = 6,
) -> Dict:
    ws = window_sizes or [1, 1, 1]
    return {
        "schema_version": "1.0.0",
        "source_tag": source_tag,
        "synthetic_test_only": True,
        "provenance": {
            "origin": "[SYNTHETIC_UNIT_TEST_ONLY]",
            "author": "pytest fixture",
            "repo_url": "",
            "commit_or_version": "unit-test",
            "source_checkpoint_path": "",
            "source_checkpoint_sha256": "",
            "training_domain": "synthetic_fixture",
            "created_at": "2026-12-19T00:00:00Z",
            "description": "[SYNTHETIC_UNIT_TEST_ONLY] tiny fixture for contract verification.",
        },
        "weights_file": "weights.safetensors",
        "weights_sha256": "0" * 64,
        "dtype": "float32",
        "hierarchy": {
            "num_levels": 3,
            "temporal_strides": [1, 2, 2],
            "latent_dims": [latent_dim, latent_dim, latent_dim],
            "action_embed_dims": [action_embed, action_embed, action_embed],
            "window_sizes": ws,
            "action_offsets": [0, 0, 0],
            "horizons": [1, 2, 4],
        },
        "input_spec": {
            "modality": "rgb_monocular",
            "in_channels": 3,
            "image_height": image_height,
            "image_width": image_width,
            "use_depth": False,
            "value_range": [0.0, 1.0],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "action_spec": {
            "action_dim": action_dim,
            "names": action_names,
            "low": [-1.0] * action_dim,
            "high": [1.0] * action_dim,
            "mean": [0.0] * action_dim,
            "std": [1.0] * action_dim,
        },
        "adaln_spec": {
            "enabled": True,
            "modulation_outputs": adaln_outputs,
            "cond_activation": "silu",
            "eps": 1e-6,
        },
        "modules": {
            "E1": {
                "arch_type": "vit",
                "patch_size": patch_size,
                "embed_dim": e1_embed,
                "num_blocks": e1_blocks,
                "num_heads": e1_heads,
                "mlp_ratio": 2.0,
                "out_dim": latent_dim,
                "use_cls_token": True,
                "norm_eps": 1e-6,
                "qkv_bias": True,
            },
            "E2": {
                "arch_type": "mlp",
                "in_dim": latent_dim * ws[1],
                "hidden_dim": latent_dim * 2,
                "out_dim": latent_dim,
                "window_size": ws[1],
                "stride": 2,
                "norm_eps": 1e-6,
            },
            "E3": {
                "arch_type": "mlp",
                "in_dim": latent_dim * ws[2],
                "hidden_dim": latent_dim * 2,
                "out_dim": latent_dim,
                "window_size": ws[2],
                "stride": 2,
                "norm_eps": 1e-6,
            },
            "A1": {
                "arch_type": "mlp",
                "in_dim": action_dim,
                "hidden_dim": action_embed * 2,
                "out_dim": action_embed,
                "interval_size": 1,
                "stride": 1,
                "norm_eps": 1e-6,
            },
            "A2": {
                "arch_type": "mlp",
                "in_dim": action_embed * 2,
                "hidden_dim": action_embed * 2,
                "out_dim": action_embed,
                "interval_size": 2,
                "stride": 2,
                "norm_eps": 1e-6,
            },
            "A3": {
                "arch_type": "mlp",
                "in_dim": action_embed * 2,
                "hidden_dim": action_embed * 2,
                "out_dim": action_embed,
                "interval_size": 2,
                "stride": 2,
                "norm_eps": 1e-6,
            },
            "P1": {
                "arch_type": "causal_transformer",
                "in_dim": latent_dim,
                "action_dim": action_embed,
                "embed_dim": pred_embed,
                "num_blocks": pred_blocks,
                "num_heads": pred_heads,
                "mlp_ratio": 2.0,
                "out_dim": latent_dim,
                "max_seq_len": 16,
                "causal": True,
                "norm_eps": 1e-6,
                "qkv_bias": True,
            },
            "P2": {
                "arch_type": "causal_transformer",
                "in_dim": latent_dim,
                "action_dim": action_embed,
                "embed_dim": pred_embed,
                "num_blocks": pred_blocks,
                "num_heads": pred_heads,
                "mlp_ratio": 2.0,
                "out_dim": latent_dim,
                "max_seq_len": 12,
                "causal": True,
                "norm_eps": 1e-6,
                "qkv_bias": True,
            },
            "P3": {
                "arch_type": "causal_transformer",
                "in_dim": latent_dim,
                "action_dim": action_embed,
                "embed_dim": pred_embed,
                "num_blocks": pred_blocks,
                "num_heads": pred_heads,
                "mlp_ratio": 2.0,
                "out_dim": latent_dim,
                "max_seq_len": 8,
                "causal": True,
                "norm_eps": 1e-6,
                "qkv_bias": True,
            },
        },
    }


def write_synthetic_bundle(bundle_dir: Path, manifest_dict: Dict, seed: int = 42) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest_path = bundle_dir / "model_manifest.yaml"
    with tmp_manifest_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest_dict, f, sort_keys=False)

    manifest = load_manifest(tmp_manifest_path)
    torch.manual_seed(seed)
    model = HJEPAANN(manifest)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # Ensure exact expected canonical keys
    assert set(sd.keys()) == set(expected_canonical_keys(manifest).keys())

    weights_path = bundle_dir / "weights.safetensors"
    save_file(sd, str(weights_path))
    manifest_dict["weights_sha256"] = sha256_file(weights_path)
    with tmp_manifest_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest_dict, f, sort_keys=False)
    return bundle_dir


@pytest.fixture
def pretrained_like_bundle(tmp_path: Path) -> Path:
    """[SYNTHETIC_UNIT_TEST_ONLY] Bundle mimicking a square 64x64 / 4-DoF pretrained H-JEPA."""
    d = make_synthetic_manifest_dict(
        source_tag="synthetic_pretrained_like",
        image_height=64,
        image_width=64,
        patch_size=16,
        e1_embed=32,
        e1_blocks=2,
        e1_heads=4,
        latent_dim=24,
        action_dim=4,
        action_names=["dx", "dy", "dz", "yaw"],
        action_embed=16,
        pred_embed=32,
        pred_blocks=2,
        pred_heads=4,
    )
    return write_synthetic_bundle(tmp_path / "synthetic_pretrained_like", d, seed=42)


@pytest.fixture
def jetauto_like_bundle(tmp_path: Path) -> Path:
    """[SYNTHETIC_UNIT_TEST_ONLY] Bundle mimicking Karol's JetAuto 160x120 / 3-DoF Mecanum spec."""
    d = make_synthetic_manifest_dict(
        source_tag="synthetic_karol_jetauto_like",
        image_height=120,
        image_width=160,
        patch_size=40,
        e1_embed=24,
        e1_blocks=1,
        e1_heads=4,
        latent_dim=16,
        action_dim=3,
        action_names=["v_x", "v_y", "omega_z"],
        action_embed=12,
        pred_embed=24,
        pred_blocks=1,
        pred_heads=4,
    )
    return write_synthetic_bundle(tmp_path / "synthetic_karol_jetauto_like", d, seed=1337)
