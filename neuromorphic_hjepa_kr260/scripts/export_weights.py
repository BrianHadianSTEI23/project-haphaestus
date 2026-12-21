#!/usr/bin/env python3
"""
Trained/Quantized Weight Exporter (Section 7 & 16).
Provides a clean path to replace mock weights with trained quantized PyTorch/NumPy
checkpoints without changing a single line of RTL.

Usage:
  python3 scripts/export_weights.py --input trained_weights.npz --output parameters/trained_weights/
"""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reference.fixed_point import float_to_q4_12, to_hex_signed


def export_checkpoint(npz_path: Path, out_dir: Path, manifest_template: Path) -> None:
    tmpl = json.loads(manifest_template.read_text(encoding="utf-8"))
    data = np.load(npz_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    new_manifest = dict(tmpl)
    new_manifest["disclaimer"] = f"Exported from checkpoint {npz_path.name} into Q4.12 .mem format."
    new_tensors = {}

    for name, spec in tmpl["tensors"].items():
        if name not in data.files:
            raise KeyError(f"Missing required tensor '{name}' in {npz_path}")
        arr = data[name]
        if list(arr.shape) != spec["shape"]:
            raise ValueError(f"Shape mismatch for '{name}': expected {spec['shape']}, got {list(arr.shape)}")
        if np.issubdtype(arr.dtype, np.floating):
            arr_q = np.vectorize(float_to_q4_12)(arr).astype(np.int32)
        else:
            arr_q = arr.astype(np.int32)

        lines = [to_hex_signed(int(v), spec["bits"]) for v in arr_q.flatten()]
        content = "\n".join(lines) + "\n"
        fpath = out_dir.resolve() / f"{name}.mem"
        fpath.write_text(content, encoding="utf-8")
        sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        rel_p = str(fpath.relative_to(ROOT)) if fpath.is_relative_to(ROOT) else str(fpath)
        new_tensors[name] = {**spec, "path": rel_p, "sha256": sha}

    new_manifest["tensors"] = new_tensors
    mpath = out_dir / "model_manifest.json"
    mpath.write_text(json.dumps(new_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[export_weights] Exported {len(new_tensors)} tensors to {out_dir} (manifest: {mpath})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained weights to KR260 Q4.12 .mem files")
    parser.add_argument("--input", type=Path, default=ROOT / "parameters" / "mock_weights" / "mock_weights.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "parameters" / "exported_weights")
    parser.add_argument("--manifest", type=Path, default=ROOT / "parameters" / "mock_model_manifest.json")
    args = parser.parse_args()
    export_checkpoint(args.input, args.output, args.manifest)


if __name__ == "__main__":
    main()
