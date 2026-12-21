"""Group g07 (FAST EXACT <10 MIN) entry-point: EXACT Live 79,716,150 DP Cascade
load-balanced across localhost RTX 3050 (tr=0) & ssh semar GT 1030 (tr=1), both batch_windows=48.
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

from src.stage1.grid79m.exact_live_79m import (
    compute_exact_live_tables_for_strategy,
    run_exact_live_79m_dual_gpu,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="EXACT Live 79,716,150 DP Cascade (<10 min, dual GPU).")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--no-semar", action="store_true")
    # Internal single-strategy worker mode (invoked on semar via SSH)
    parser.add_argument("--table-worker", action="store_true")
    parser.add_argument("--strategy-id", type=int, default=0)
    parser.add_argument("--out-table", default=None)
    parser.add_argument("--batch-windows", type=int, default=48)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    if args.table_worker:
        assert args.out_table is not None
        res = compute_exact_live_tables_for_strategy(
            args.strategy_id,
            REPO_ROOT / cfg["results_root"],
            cfg["snn"],
            Path(args.out_table).expanduser(),
            device=args.device,
            batch_windows=args.batch_windows,
        )
        print(json.dumps(res))
        return 0

    summ = run_exact_live_79m_dual_gpu(cfg, REPO_ROOT, use_semar=not args.no_semar)
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
