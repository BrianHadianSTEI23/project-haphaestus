"""Standalone CLI validator for canonical H-JEPA Stage I checkpoint bundles.

Usage:
    python -m src.stage1.checkpoints.validate_bundle --bundle checkpoints/bundles/karol_jetauto_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

from .ann_hjepa import HJEPAANN
from .loader import load_state_dict_file, verify_state_dict_contract
from .schema import (
    REQUIRED_STRIDES,
    BundleManifest,
    ManifestValidationError,
    load_manifest,
    sha256_file,
)


def validate_bundle(bundle_dir: Path | str, run_smoke_test: bool = True) -> Dict[str, object]:
    """Run all contract checks on a checkpoint bundle and return a diagnostic report."""
    bundle_path = Path(bundle_dir)
    errors: List[str] = []
    checks: Dict[str, str] = {}

    manifest_path = bundle_path / "model_manifest.yaml"
    if not manifest_path.exists():
        return {"valid": False, "bundle": str(bundle_path), "errors": [f"Missing {manifest_path}"], "checks": checks}

    manifest: BundleManifest
    try:
        manifest = load_manifest(manifest_path)
        checks["manifest_schema"] = "PASS"
    except Exception as exc:
        return {"valid": False, "bundle": str(bundle_path), "errors": [f"Manifest invalid: {exc}"], "checks": checks}

    if tuple(manifest.hierarchy.temporal_strides) != REQUIRED_STRIDES:
        errors.append(f"Stride must be {list(REQUIRED_STRIDES)}, got {list(manifest.hierarchy.temporal_strides)}")
        checks["temporal_strides"] = "FAIL"
    else:
        checks["temporal_strides"] = "PASS"

    weights_path = bundle_path / manifest.weights_file
    if not weights_path.exists():
        errors.append(f"Missing weights file: {weights_path}")
        checks["weights_exists"] = "FAIL"
        return {"valid": False, "bundle": str(bundle_path), "errors": errors, "checks": checks}
    checks["weights_exists"] = "PASS"

    actual_sha = sha256_file(weights_path)
    if actual_sha != manifest.weights_sha256:
        errors.append(f"SHA-256 mismatch: got {actual_sha}, expected {manifest.weights_sha256}")
        checks["weights_sha256"] = "FAIL"
    else:
        checks["weights_sha256"] = "PASS"

    try:
        state_dict = load_state_dict_file(weights_path, map_location="cpu")
        checks["weights_safe_load"] = "PASS"
    except Exception as exc:
        errors.append(f"Failed to safely load weights: {exc}")
        checks["weights_safe_load"] = "FAIL"
        return {"valid": False, "bundle": str(bundle_path), "errors": errors, "checks": checks}

    try:
        verify_state_dict_contract(state_dict, manifest)
        checks["canonical_keys_shapes_finite"] = "PASS"
    except Exception as exc:
        errors.append(f"State dict contract error: {exc}")
        checks["canonical_keys_shapes_finite"] = "FAIL"
        return {"valid": False, "bundle": str(bundle_path), "errors": errors, "checks": checks}

    if run_smoke_test:
        try:
            model = HJEPAANN(manifest)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            with torch.no_grad():
                H = manifest.input_spec.image_height
                W = manifest.input_spec.image_width
                C = manifest.input_spec.in_channels
                S = max(4, manifest.hierarchy.window_sizes[1] * 2 * manifest.hierarchy.window_sizes[2])
                S = min(S, min(manifest.p1.max_seq_len, max(4, S)))
                imgs = torch.zeros(1, S, C, H, W)
                acts = torch.zeros(1, S, manifest.action_spec.action_dim)
                out = model(imgs, acts)
                z1, z2, z3 = out["z"]
                p1, p2, p3 = out["z_hat"]
                for idx, (z, p) in enumerate(((z1, p1), (z2, p2), (z3, p3)), start=1):
                    if not torch.isfinite(z).all() or not torch.isfinite(p).all():
                        raise RuntimeError(f"Non-finite output at level {idx}")
                checks["forward_smoke_test"] = "PASS"

                # Causality test on P1, P2, P3: perturbing future token j > i must give 0 diff at i
                for lvl, pred_mod in ((1, model.P1), (2, model.P2), (3, model.P3)):
                    seq_l = min(4, pred_mod.spec.max_seq_len)
                    if seq_l < 2:
                        continue
                    z_in = torch.randn(1, seq_l, pred_mod.spec.in_dim)
                    a_in = torch.randn(1, seq_l, pred_mod.spec.action_dim)
                    z_pert = z_in.clone()
                    a_pert = a_in.clone()
                    z_pert[:, -1, :] += 5.0
                    a_pert[:, -1, :] += 5.0
                    y_ref = pred_mod(z_in, a_in)
                    y_pert = pred_mod(z_pert, a_pert)
                    max_diff = (y_ref[:, :-1, :] - y_pert[:, :-1, :]).abs().max().item()
                    if max_diff > 1e-6:
                        raise RuntimeError(f"Causality violated in P{lvl}: max_diff={max_diff:.3e}")
                checks["causality_smoke_test"] = "PASS"
        except Exception as exc:
            errors.append(f"Smoke test failed: {exc}")
            checks.setdefault("forward_smoke_test", "FAIL")

    return {
        "valid": len(errors) == 0,
        "bundle": str(bundle_path),
        "source_tag": manifest.source_tag,
        "synthetic_test_only": manifest.synthetic_test_only,
        "num_tensors": len(state_dict),
        "errors": errors,
        "checks": checks,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a canonical H-JEPA Stage I checkpoint bundle.")
    parser.add_argument("--bundle", required=True, help="Path to checkpoint bundle directory.")
    parser.add_argument("--no-smoke-test", action="store_true", help="Skip forward and causality smoke tests.")
    parser.add_argument("--json", action="store_true", help="Output report as JSON.")
    args = parser.parse_args(argv)

    report = validate_bundle(args.bundle, run_smoke_test=not args.no_smoke_test)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "VALID" if report["valid"] else "INVALID"
        print(f"[{status}] Bundle: {report['bundle']}")
        if "source_tag" in report:
            print(f"  source_tag: {report['source_tag']} (synthetic_test_only={report.get('synthetic_test_only', False)})")
        for k, v in report["checks"].items():
            print(f"  - {k}: {v}")
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
