"""Group g07 entry-point: brute-force live 79,716,150 distributed runner
with dynamic work-stealing load balancing across localhost RTX 3050 & ssh semar GT 1030.

Example (full run from your local terminal):
    .venv/bin/python experiments/stage1_grid79m/groups/g07_bruteforce_live_distributed/main.py \\
      --config configs/stage1/grid79m_config.yaml \\
      --workers local:cuda,semar:cuda \\
      --resume
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1.grid79m.distributed import (
    bootstrap_semar,
    run_distributed_coordinator,
    run_single_live_chunk,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Group g07: Distributed brute-force live 79,716,150 runner.")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--workers", default="local:cuda,semar:cuda")
    parser.add_argument("--bootstrap-semar", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--max-configs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    # Internal worker mode (invoked automatically over SSH on semar)
    parser.add_argument("--worker-mode", action="store_true")
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--out-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-windows", type=int, default=16)
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))

    if args.worker_mode:
        assert args.end_id is not None and args.out_path is not None
        out_p = Path(args.out_path).expanduser()
        res = run_single_live_chunk(
            args.start_id,
            args.end_id,
            REPO_ROOT / cfg["results_root"],
            cfg["snn"],
            out_p,
            device=args.device,
            batch_windows=args.batch_windows,
        )
        print(json.dumps(res))
        return 0

    if args.bootstrap_semar:
        bs = bootstrap_semar(cfg, REPO_ROOT)
        print(json.dumps(bs, indent=2))

    workers = [w.strip() for w in args.workers.split(",") if w.strip()]
    res = run_distributed_coordinator(
        cfg,
        REPO_ROOT,
        workers=workers,
        start_id=args.start_id,
        max_configs=args.max_configs,
        resume=args.resume,
        benchmark_only=args.benchmark_only,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
