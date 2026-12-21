"""Sequential orchestrator for Stage I grid79m (g00 -> g01 -> g02 -> g03 -> g04 -> g05 -> g06)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GROUPS = [
    ("g00_ann_cache", []),
    ("g01_e1_visual", ["--resume"]),
    ("g02_latent_encoders", ["--resume"]),
    ("g03_action_encoders", ["--resume"]),
    ("g04_predictors", ["--resume"]),
    ("g05_exhaustive_79m_eval", ["--resume"]),
    ("g06_live_cascade_verify", []),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage I grid79m groups sequentially with gate checks.")
    parser.add_argument("--config", default="configs/stage1/grid79m_config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    py = sys.executable
    for gname, extra in GROUPS:
        script = REPO_ROOT / "experiments/stage1_grid79m/groups" / gname / "main.py"
        cmd = [py, str(script), "--config", args.config]
        if gname != "g05_exhaustive_79m_eval":
            cmd += ["--device", args.device]
        cmd += extra
        print(f"\n=== RUNNING {gname} ===")
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    print("\n=== ALL g00..g06 COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
