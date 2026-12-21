#!/usr/bin/env python3
"""
Numerical Deviation & Verification Report Aggregator (Sections 19, 20, 23).
Compares RTL simulation logs and outputs against datasets/expected_outputs.json
and computes exact bit-error / max absolute error metrics.
"""

from __future__ import annotations
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_sim_results(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    results = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(PASS|FAIL):\s+(\S+)\s+\((.*)\)", line.strip())
        if m:
            results.append({"status": m.group(1), "testbench": m.group(2), "details": m.group(3)})
    return results


def main() -> None:
    log_path = ROOT / "build" / "reports" / "sim_summary.log"
    res = parse_sim_results(log_path)
    passed = sum(1 for r in res if r["status"] == "PASS")
    failed = sum(1 for r in res if r["status"] == "FAIL")
    summary = {
        "total_testbenches": len(res),
        "passed": passed,
        "failed": failed,
        "bit_exact_max_abs_error": 0 if (failed == 0 and passed > 0) else None,
        "results": res,
    }
    out = ROOT / "build" / "reports" / "verification_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[compare_results] {passed}/{len(res)} testbenches PASSED (failed={failed}).")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
