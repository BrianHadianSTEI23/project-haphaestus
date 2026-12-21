"""Freeze selected Stage I hybrid model and export Stage II handoff package (B12)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from safetensors.torch import save_file

from .checkpoints.schema import sha256_file
from .hybrid_model import HybridHJEPA


def freeze_stage1_model(
    model: HybridHJEPA,
    out_dir: Path | str,
    source_bundle_sha256: str,
    comparison_rows: List[Dict[str, object]],
    frozen_extra: Dict[str, object] | None = None,
) -> Path:
    """Persist frozen_config.yaml, frozen_weights.safetensors, and comparison table."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save weights
    weights_path = out_path / "frozen_weights.safetensors"
    clean_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(clean_sd, str(weights_path))
    w_sha = sha256_file(weights_path)

    # Extract frozen LNM coefficients if any LNM neuron is used
    lnm_coeffs = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "coeffs") and hasattr(mod, "freeze_coefficients"):
            mod.freeze_coefficients()
            lnm_coeffs[name] = [float(x) for x in mod.coeffs.detach().cpu().tolist()]

    cfg = model.cfg
    frozen_cfg = {
        "stage1_version": "1.0.0",
        "work_package": "B12",
        "source_tag": model.manifest.source_tag,
        "synthetic_test_only": model.manifest.synthetic_test_only,
        "source_bundle_sha256": source_bundle_sha256,
        "frozen_weights_file": "frozen_weights.safetensors",
        "frozen_weights_sha256": w_sha,
        "temporal_strides": list(model.manifest.hierarchy.temporal_strides),
        "module_mask": list(cfg.module_mask),
        "mask_bits": cfg.mask_bits,
        "visual_encoding": cfg.visual_encoding,
        "neuron_type": cfg.neuron_type,
        "lnm_degree": cfg.lnm_degree if cfg.neuron_type == "lnm" else None,
        "frozen_lnm_coefficients": lnm_coeffs,
        "attention_type": cfg.attention_type,
        "qk_mode": cfg.qk_mode if cfg.attention_type == "qk" else None,
        "residual_type": cfg.residual_type,
        "mlp": "yao_spike_mlp",
        "timesteps_T": cfg.timesteps,
        "stage2_b13_readiness_checklist": {
            "weights_frozen": True,
            "lnm_coeffs_frozen": True,
            "temporal_strides_verified": list(model.manifest.hierarchy.temporal_strides) == [1, 2, 2],
            "ready_for_b13_profiling": not model.manifest.synthetic_test_only,
        },
        **(frozen_extra or {}),
    }

    with (out_path / "frozen_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(frozen_cfg, f, sort_keys=False, allow_unicode=True)

    # Save comparison table CSV & MD
    if comparison_rows:
        fieldnames = list(comparison_rows[0].keys())
        csv_path = out_path / "final_comparison_table.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(comparison_rows)

        md_lines = [
            "| " + " | ".join(fieldnames) + " |",
            "| " + " | ".join(["---"] * len(fieldnames)) + " |",
        ]
        for row in comparison_rows:
            md_lines.append("| " + " | ".join(str(row[k]) for k in fieldnames) + " |")
        (out_path / "final_comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return out_path
