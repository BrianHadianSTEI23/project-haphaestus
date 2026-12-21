#!/usr/bin/env python3
"""
Host-Side AMD Kria KR260 PS Driver & Inference Runner (ARM Cortex-A53).
Supports:
  - Hardware mode (--hw): maps AXI4-Lite control registers at 0xA000_0000 via /dev/mem
    and communicates with hjepa_snn_top PL accelerator.
  - Verification/Golden mode (--verify): runs the deterministic Python golden reference
    directly on the KR260 ARM Cortex-A53 PS to benchmark CPU vs. FPGA PL latency.
"""

from __future__ import annotations
import argparse
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reference.hierarchical_model import HierarchicalHJEPAModel

AXI_BASE_ADDR = 0xA0000000
AXI_MAP_SIZE  = 0x1000
REG_CTRL      = 0x00
REG_STATUS    = 0x04
REG_TIMING    = 0x08
REG_HIER      = 0x0C
REG_CYC_TOT   = 0x28
REG_CYC_ENC   = 0x2C
REG_CYC_L1    = 0x30
REG_CYC_L2    = 0x34
REG_VERSION   = 0x3C


def run_ps_benchmark() -> None:
    manifest = json.loads((ROOT / "parameters" / "mock_model_manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["synthesized_config"]
    npz = np.load(ROOT / "parameters" / "mock_weights" / "mock_weights.npz")
    weights = {k: npz[k] for k in npz.files}
    meta = json.loads((ROOT / "datasets" / "mock_robot_data" / "scenario_A_straight.json").read_text(encoding="utf-8"))
    imgs = np.load(ROOT / "datasets" / "mock_robot_data" / "scenario_A_straight_images.npy")

    model = HierarchicalHJEPAModel(weights, cfg)
    t0 = time.perf_counter()
    res = model.step_observe_and_predict(
        imgs[0],
        meta["steps"][0]["proprio_q4_12"],
        meta["steps"][0]["action_q4_12"],
        t_steps=cfg["T_STEPS"],
        horizon=2,
        readout_mode=0,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[KR260 Host PS] 1-step full hierarchical SNN reference time: {dt_ms:.2f} ms")
    print(f"[KR260 Host PS] Fused L1 latent (Q4.12): {res['fused_latent_l1']}")
    print(f"[KR260 Host PS] L1 Rollout[0]   (Q4.12): {res['l1_rollout'][0]}")
    print(f"[KR260 Host PS] L2 Rollout[0]   (Q4.12): {res['l2_rollout'][0]}")


def probe_axi_hw() -> None:
    if not os.path.exists("/dev/mem"):
        print("[KR260 HW] /dev/mem not accessible.")
        return
    with open("/dev/mem", "r+b") as f:
        mm = mmap.mmap(f.fileno(), AXI_MAP_SIZE, offset=AXI_BASE_ADDR)
        ver = struct.unpack("<I", mm[REG_VERSION:REG_VERSION + 4])[0]
        st  = struct.unpack("<I", mm[REG_STATUS:REG_STATUS + 4])[0]
        print(f"[KR260 HW] VERSION_ID=0x{ver:08X}, STATUS=0x{st:08X}")
        mm.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hw", action="store_true", help="Probe AXI4-Lite PL registers at 0xA000_0000")
    p.add_argument("--verify", action="store_true", help="Run golden-reference PS benchmark")
    args = p.parse_args()
    if args.hw:
        probe_axi_hw()
    else:
        run_ps_benchmark()


if __name__ == "__main__":
    main()
