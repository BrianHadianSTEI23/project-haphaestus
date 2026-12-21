"""Group g05 entry-point: evaluate ALL 79,716,150 configs into 450 Zstd Parquet shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1.grid79m.evaluator_79m import run_exhaustive_79m_eval
from src.stage1.grid79m.space import NUM_SHARDS


def main() -> int:
    parser = argparse.ArgumentParser(description="Group g05: Exhaustive 79,716,150-config Parquet evaluation.")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--shard-end", type=int, default=NUM_SHARDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    summary = run_exhaustive_79m_eval(
        cfg, REPO_ROOT, shard_start=args.shard_start, shard_end=args.shard_end, resume=args.resume
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
