"""Group g01 entry-point: E1 visual encoder (25 states x 2 strategies = 48 SNN + 1 ANN ref)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1.grid79m.module_trainer import run_module_group


def main() -> int:
    parser = argparse.ArgumentParser(description="Group g01: E1 visual encoder SNN variants.")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    res = run_module_group("g01_e1_visual", ["E1"], cfg, REPO_ROOT, dev, resume=args.resume)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
