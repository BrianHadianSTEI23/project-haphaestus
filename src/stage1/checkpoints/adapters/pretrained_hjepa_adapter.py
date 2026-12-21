"""Adapter converting official pretrained H-JEPA checkpoints (Zhang et al., 2026)
into the canonical Stage I checkpoint bundle format.

Official pretrained source:
  - Code: https://github.com/kevinghst/H-JEPA
  - Weights: https://huggingface.co/datasets/jepa-world-models/h-jepa

Guardrail:
  - Never synthesizes/randomizes missing weights.
  - Strictly rejects incompatible legacy checkpoints (e.g., 2-level Conv+MLP prototypes)
    with a clear diagnostic error.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping, Optional

import torch

from ..loader import save_state_dict_file, verify_state_dict_contract
from ..schema import (
    BundleManifest,
    expected_canonical_keys,
    load_manifest,
    save_manifest,
    sha256_file,
)


class IncompatibleCheckpointError(ValueError):
    """Raised when a source checkpoint does not match the 3-level H-JEPA contract."""


class PretrainedHJEPAAdapter:
    """Maps raw pretrained H-JEPA state_dict keys to canonical 9-module Stage I keys."""

    def __init__(self, key_map: Optional[Mapping[str, str]] = None):
        # Explicit mapping override for specific upstream release revisions.
        self.key_map = dict(key_map) if key_map else {}

    @staticmethod
    def inspect_raw_checkpoint(ckpt_path: Path) -> Dict[str, torch.Tensor]:
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Pretrained H-JEPA checkpoint not found: {ckpt_path}\n"
                "Download official checkpoints from:\n"
                "  https://huggingface.co/datasets/jepa-world-models/h-jepa\n"
                "Example:\n"
                "  hf download jepa-world-models/h-jepa --local-dir checkpoints/raw/pretrained_hjepa --exclude 'droid/*'"
            )
        if ckpt_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(ckpt_path), device="cpu")
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            for field in ("state_dict", "model_state_dict", "model"):
                if field in obj and isinstance(obj[field], dict):
                    obj = obj[field]
                    break
            return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
        raise IncompatibleCheckpointError(f"Unsupported checkpoint container type: {type(obj)}")

    @staticmethod
    def _default_key_transform(raw_key: str) -> str:
        """Normalize common upstream H-JEPA module prefixes to E1..E3, A1..A3, P1..P3."""
        prefixes = {
            "state_encoders.0.": "E1.",
            "state_encoders.1.": "E2.",
            "state_encoders.2.": "E3.",
            "encoders.0.": "E1.",
            "encoders.1.": "E2.",
            "encoders.2.": "E3.",
            "action_encoders.0.": "A1.",
            "action_encoders.1.": "A2.",
            "action_encoders.2.": "A3.",
            "predictors.0.": "P1.",
            "predictors.1.": "P2.",
            "predictors.2.": "P3.",
        }
        for src, dst in prefixes.items():
            if raw_key.startswith(src):
                return dst + raw_key[len(src):]
        return raw_key

    def remap_state_dict(
        self, raw_sd: Mapping[str, torch.Tensor], manifest: BundleManifest
    ) -> Dict[str, torch.Tensor]:
        """Remap raw keys strictly into canonical keys with 1-to-1 coverage verification."""
        # Detect legacy 2-level prototype (e.g., world_models_fpga/checkpoints_v4/hjepa_best.pt)
        if "macro_predictor.fc1.weight" in raw_sd or "micro_predictor.pol_fc1.weight" in raw_sd:
            raise IncompatibleCheckpointError(
                "Detected legacy 2-level Conv+MLP H-JEPA prototype checkpoint "
                "(contains macro_predictor/micro_predictor), NOT a 3-level ViT + 3 action encoders "
                "+ 3 causal Transformer predictors H-JEPA (Zhang et al., 2026)."
            )

        out: Dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            dst = self.key_map.get(k, self._default_key_transform(k))
            out[dst] = v.detach().cpu().contiguous()

        verify_state_dict_contract(out, manifest)
        return out


def convert_pretrained_hjepa_to_bundle(
    raw_checkpoint_path: Path | str,
    manifest_template_path: Path | str,
    output_bundle_dir: Path | str,
    weights_format: str = "safetensors",
    key_map: Optional[Mapping[str, str]] = None,
) -> Path:
    """Convert raw pretrained H-JEPA checkpoint into canonical bundle directory."""
    raw_path = Path(raw_checkpoint_path)
    out_dir = Path(output_bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = PretrainedHJEPAAdapter(key_map=key_map)
    raw_sd = adapter.inspect_raw_checkpoint(raw_path)
    manifest = load_manifest(Path(manifest_template_path))
    canonical_sd = adapter.remap_state_dict(raw_sd, manifest)

    weights_file = f"weights.{weights_format}"
    weights_path = save_state_dict_file(canonical_sd, out_dir / weights_file)
    w_sha = sha256_file(weights_path)
    src_sha = sha256_file(raw_path)

    raw_dict = manifest.to_dict()
    raw_dict["weights_file"] = weights_file
    raw_dict["weights_sha256"] = w_sha
    raw_dict["provenance"]["source_checkpoint_path"] = str(raw_path)
    raw_dict["provenance"]["source_checkpoint_sha256"] = src_sha
    raw_dict["provenance"]["created_at"] = datetime.now(timezone.utc).isoformat()

    manifest_out = out_dir / "model_manifest.yaml"
    import yaml

    with manifest_out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(raw_dict, f, sort_keys=False, allow_unicode=True)

    # Verify generated bundle metadata loads cleanly
    _ = load_manifest(manifest_out)
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert raw pretrained H-JEPA checkpoint to canonical bundle.")
    parser.add_argument("--raw-checkpoint", required=True, help="Path to raw pretrained H-JEPA .pt/.safetensors file.")
    parser.add_argument("--manifest-template", required=True, help="Path to template model_manifest.yaml.")
    parser.add_argument("--output-dir", default="checkpoints/bundles/pretrained_hjepa", help="Output bundle directory.")
    parser.add_argument("--format", choices=["safetensors", "pt"], default="safetensors")
    args = parser.parse_args()

    out = convert_pretrained_hjepa_to_bundle(
        raw_checkpoint_path=args.raw_checkpoint,
        manifest_template_path=args.manifest_template,
        output_bundle_dir=args.output_dir,
        weights_format=args.format,
    )
    print(f"Converted bundle written to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
