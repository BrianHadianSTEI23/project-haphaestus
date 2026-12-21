"""Universal canonical loader for Stage I H-JEPA checkpoint bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from .ann_hjepa import HJEPAANN
from .schema import BundleManifest, expected_canonical_keys, load_manifest, sha256_file


def load_state_dict_file(weights_path: Path, map_location: str = "cpu") -> Dict[str, torch.Tensor]:
    """Load pure tensor state_dict from .safetensors or weights_only .pt."""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(weights_path), device=map_location)
    if weights_path.suffix == ".pt":
        sd = torch.load(weights_path, map_location=map_location, weights_only=True)
        if not isinstance(sd, dict):
            raise ValueError(f"Expected pure tensor state_dict dict in {weights_path}, got {type(sd)}")
        return sd
    raise ValueError(f"Unsupported weights extension: {weights_path.suffix}")


def save_state_dict_file(state_dict: Dict[str, torch.Tensor], weights_path: Path) -> Path:
    """Save pure tensor state_dict as .safetensors or .pt."""
    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if weights_path.suffix == ".safetensors":
        from safetensors.torch import save_file

        tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
        save_file(tensors, str(weights_path))
    elif weights_path.suffix == ".pt":
        tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
        torch.save(tensors, weights_path)
    else:
        raise ValueError(f"Unsupported weights extension: {weights_path.suffix}")
    return weights_path


def verify_state_dict_contract(
    state_dict: Dict[str, torch.Tensor], manifest: BundleManifest
) -> None:
    """Verify exact 1-to-1 key coverage, shapes, and finite values."""
    expected = expected_canonical_keys(manifest)
    missing = sorted(set(expected.keys()) - set(state_dict.keys()))
    extra = sorted(set(state_dict.keys()) - set(expected.keys()))
    if missing:
        raise KeyError(f"Missing canonical keys ({len(missing)}): {missing[:10]}")
    if extra:
        raise KeyError(f"Unexpected extra keys ({len(extra)}): {extra[:10]}")

    for k, exp_shape in expected.items():
        t = state_dict[k]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Key '{k}' is not a torch.Tensor: {type(t)}")
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"Shape mismatch for '{k}': got {tuple(t.shape)}, expected {exp_shape}")
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values (NaN/Inf) detected in tensor '{k}'")


def load_bundle(
    bundle_dir: Path | str,
    device: str | torch.device = "cpu",
    verify_sha256: bool = True,
    strict: bool = True,
) -> Tuple[HJEPAANN, BundleManifest]:
    """Load and instantiate a dynamic ANN H-JEPA model from any canonical bundle."""
    bundle_path = Path(bundle_dir)
    manifest = load_manifest(bundle_path / "model_manifest.yaml")
    weights_path = bundle_path / manifest.weights_file

    if verify_sha256:
        actual_sha = sha256_file(weights_path)
        if actual_sha != manifest.weights_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {weights_path}: got {actual_sha}, expected {manifest.weights_sha256}"
            )

    state_dict = load_state_dict_file(weights_path, map_location="cpu")
    verify_state_dict_contract(state_dict, manifest)

    model = HJEPAANN(manifest)
    model.load_state_dict(state_dict, strict=strict)
    model.to(device)
    model.eval()
    return model, manifest
