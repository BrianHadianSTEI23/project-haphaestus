"""Group g00 entry-point: build real ANN I/O cache & B02 baseline metrics."""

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

from src.stage1.grid79m.data_cache import build_ann_cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Group g00: Cache real ANN I/O & B02 baseline.")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    out = build_ann_cache(cfg, REPO_ROOT, dev)
    print(json.dumps({"group": "g00_ann_cache", "out_dir": str(out), "device": str(dev)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
