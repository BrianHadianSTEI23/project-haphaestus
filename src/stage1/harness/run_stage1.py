"""Swappable single entry-point CLI runner for Stage I (B07).

Usage:
    # Current (pretrained H-JEPA once downloaded & adapted):
    python -m src.stage1.harness.run_stage1 \
        --checkpoint-bundle checkpoints/bundles/pretrained_hjepa \
        --protocol configs/stage1/protocol_b01.yaml

    # Future (Karol's JetAuto bundle — ZERO code changes!):
    python -m src.stage1.harness.run_stage1 \
        --checkpoint-bundle checkpoints/bundles/karol_jetauto_v1 \
        --protocol configs/stage1/protocol_b01.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml

from ..checkpoints.loader import load_bundle
from ..checkpoints.validate_bundle import validate_bundle
from ..conversion import calibrate_module
from ..hybrid_model import HybridConfig, HybridHJEPA, enumerate_allocations
from ..metrics import compute_prediction_errors, select_pareto_shortlist


def run_stage1_pipeline(
    checkpoint_bundle: Path | str,
    protocol_path: Path | str = "configs/stage1/protocol_b01.yaml",
    max_allocations: Optional[int] = None,
    dry_run: bool = False,
    results_root: Optional[Path | str] = None,
    device: str = "cpu",
) -> Dict[str, object]:
    """Validate bundle, run deterministic evaluation, and save isolated per-source_tag outputs."""
    bundle_path = Path(checkpoint_bundle)
    proto = yaml.safe_load(Path(protocol_path).read_text(encoding="utf-8"))

    # Fail-fast validation of canonical bundle contract
    val_report = validate_bundle(bundle_path, run_smoke_test=True)
    if not val_report["valid"]:
        raise RuntimeError(f"Bundle validation failed for {bundle_path}: {val_report['errors']}")

    ann_model, manifest = load_bundle(bundle_path, device=device)
    source_tag = manifest.source_tag

    root = Path(results_root) if results_root else Path(proto.get("results_root", "results/stage1"))
    out_dir = root / source_tag / "phase_04_allocation_b08"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(proto["seeds"]["primary"]))
    B = 1 if dry_run else 2
    S = 8
    imgs = torch.rand(
        B,
        S,
        manifest.input_spec.in_channels,
        manifest.input_spec.image_height,
        manifest.input_spec.image_width,
        device=device,
    )
    acts = torch.randn(B, S, manifest.action_spec.action_dim, device=device)

    with torch.no_grad():
        ann_out = ann_model(imgs, acts)
        z_hat_ref = ann_out["z_hat"]

    allocs = enumerate_allocations()
    if max_allocations is not None:
        allocs = allocs[:max_allocations]

    base_snn = proto["screening"]["baseline_internal_snn"]
    T = int(proto["snn_defaults"]["timesteps_T"])
    records: List[Dict[str, object]] = []

    for mask in allocs:
        enc = "direct" if mask[0] == 1 else "conventional"
        cfg = HybridConfig(
            module_mask=mask,
            visual_encoding=enc if enc != "conventional" else "direct",
            neuron_type=base_snn["neuron"],
            attention_type=base_snn["attention"],
            residual_type=base_snn["residual"],
            timesteps=T,
            beta=float(proto["snn_defaults"]["lif_beta"]),
            v_th=float(proto["snn_defaults"]["lif_vth"]),
        )
        hybrid = HybridHJEPA(ann_model, manifest, cfg, copy_weights=True).to(device)
        hybrid.eval()
        with torch.no_grad():
            h_out = hybrid(imgs, acts)
        errs = compute_prediction_errors(h_out["z_hat"], z_hat_ref)
        spike_stats = hybrid.collect_all_spike_stats()

        records.append(
            {
                "mask_id": cfg.mask_id,
                "mask_bits": cfg.mask_bits,
                "visual_encoding": enc,
                "num_snn_modules": cfg.num_snn_modules,
                "eps_pred_l1": errs["eps_pred_l1"],
                "eps_pred_l2": errs["eps_pred_l2"],
                "eps_pred_l3": errs["eps_pred_l3"],
                "eps_pred_aggregate": errs["eps_pred_aggregate"],
                "mean_firing_rate": spike_stats["mean_firing_rate"],
                "spike_sparsity": spike_stats["spike_sparsity"],
                "synthetic_test_only": manifest.synthetic_test_only,
            }
        )

    csv_path = out_dir / "all_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    shortlist = select_pareto_shortlist(records, max_size=int(proto["screening"]["max_shortlist_size"]))
    shortlist_path = out_dir / "shortlist.json"
    shortlist_path.write_text(json.dumps(shortlist, indent=2), encoding="utf-8")

    return {
        "source_tag": source_tag,
        "synthetic_test_only": manifest.synthetic_test_only,
        "num_evaluated": len(records),
        "shortlist_size": len(shortlist),
        "out_dir": str(out_dir),
        "csv_path": str(csv_path),
        "shortlist_path": str(shortlist_path),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage I Swappable Hybrid ANN-SNN Harness (B07).")
    parser.add_argument("--checkpoint-bundle", required=True, help="Path to canonical checkpoint bundle.")
    parser.add_argument("--protocol", default="configs/stage1/protocol_b01.yaml")
    parser.add_argument("--max-allocations", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    summary = run_stage1_pipeline(
        checkpoint_bundle=args.checkpoint_bundle,
        protocol_path=args.protocol,
        max_allocations=args.max_allocations,
        dry_run=args.dry_run,
        results_root=args.results_root,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
