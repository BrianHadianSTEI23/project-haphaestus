"""Group g06 entry-point: true live E2E CUDA cascade on 750 candidates + Spearman + B12 freeze."""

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

from src.stage1.grid79m.live_cascade import run_g06_live_and_freeze


def main() -> int:
    parser = argparse.ArgumentParser(description="Group g06: Live E2E cascade on 750 candidates & freeze.")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    res = run_g06_live_and_freeze(cfg, REPO_ROOT, dev)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
