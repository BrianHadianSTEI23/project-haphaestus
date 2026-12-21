# Deployment Guide — AMD Kria KR260 Robotics Starter Kit

## 1. Prerequisites
- Host workstation: AMD Vivado 2023.2, Python 3.10+, NumPy, Icarus Verilog 11+ (or Vivado `xsim`).
- Target board: AMD Kria KR260 running Ubuntu 22.04 LTS (`5.15.0-1080-xilinx-zynqmp`, verified reachable at `10.42.0.102`, `/sys/class/fpga_manager/fpga0/state = operating`, `xmutil` installed).

## 2. Generate Mock Weights, Mock Robot Data & Golden Reference
```bash
cd neuromorphic_hjepa_kr260
python3 scripts/generate_mock_weights.py
python3 scripts/generate_mock_robot_data.py
python3 reference/inference.py
```

## 3. Run Self-Checking RTL Simulations
Run all 10 unit and system testbenches against the Python golden vectors:
```bash
bash scripts/run_all_tests.sh
python3 scripts/compare_results.py
```

## 4. Vivado Project Creation & Synthesis (100 MHz Target)
```bash
# Create full Vivado project
vivado -mode batch -notrace -source vivado/create_project.tcl

# Run Out-Of-Context Synthesis + Utilization + Timing + Power Reports
vivado -mode batch -notrace -source vivado/build.tcl
```
Reports are written to `build/reports/utilization_synth.rpt`, `utilization_hier.rpt`, `timing_synth.rpt`, and `power_synth.rpt`.

## 5. Full Implementation & Bitstream Generation (PS-PL Integration)
1. Open `build/vivado_hjepa/hjepa_kr260.xpr` in Vivado 2023.2.
2. Create a Block Design with `zynq_ultra_ps_e` (board preset `kr260_som`, `pl_clk0 = 100 MHz`, `M_AXI_HPM0_FPD` enabled, `S_AXI_HP0_FPD` enabled for AXI DMA).
3. Connect `M_AXI_HPM0_FPD` via AXI SmartConnect to `hjepa_snn_top/s_axi_*` at `0xA000_0000` (4 KB), and connect `axi_dma` MM2S/S2MM channels to `hjepa_snn_top/s_axis_*` and `m_axis_*`.
4. Run `opt_design`, `place_design`, `route_design`, and `write_bitstream -bin_file hjepa_kr260.bit`.

## 6. KR260 Firmware Packaging & Deployment
Package the `.bit.bin`, compiled device-tree overlay (`.dtbo`), and `shell.json` into `/lib/firmware/xilinx/hjepa_snn/` on the KR260:
```bash
scp hjepa_kr260.bit.bin hjepa_kr260.dtbo shell.json ubuntu@10.42.0.102:~/hjepa_fw/
ssh ubuntu@10.42.0.102 "sudo mkdir -p /lib/firmware/xilinx/hjepa_snn && \
  sudo cp ~/hjepa_fw/* /lib/firmware/xilinx/hjepa_snn/ && \
  sudo xmutil unloadapp && sudo xmutil loadapp hjepa_snn"
```

## 7. Replacing Mock Weights with Trained Quantized Parameters
No RTL edits are required. Export a trained PyTorch/NumPy `.npz` checkpoint into Q4.12 `.mem` files:
```bash
python3 scripts/export_weights.py --input path/to/trained.npz --output parameters/trained_weights/
```
Re-synthesize with `WDIR="parameters/trained_weights"` (for BRAM initialization) or stream updated Q4.12 weights at runtime through the `PARAM_LOAD` (`0x24`) register / PS DDR DMA channel.

## 8. Host-Side Inference & Planner Communication
On the KR260 ARM Cortex-A53 host:
1. Map `0xA000_0000` via `/dev/mem` or UIO; verify `VERSION_ID` (`0x3C`) reads `0x484A0100`.
2. Write `CFG_TIMING` (`0x08`) and `CFG_HIER` (`0x0C`).
3. DMA-stream a 777-word frame (`RGB + Proprio + Action`, `TLAST` on word 776) into `s_axis`.
4. Write `0x1` to `CTRL` (`0x00`) to start inference; poll `STATUS[1]` (`done_sticky`) or wait on AXI DMA S2MM completion for the 37-word predicted rollout packet.
5. Pass predicted L1/L2 latent rollouts to the host-side MPC/CEM planner and safety controller to issue Mecanum wheel velocity commands.
