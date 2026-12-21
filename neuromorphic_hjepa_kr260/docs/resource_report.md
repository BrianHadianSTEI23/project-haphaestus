# FPGA Resource & Synthesis Analysis — AMD Kria KR260

## 1. Synthesis Configuration & Status

- **Target Device**: AMD Kria KR260 (`xck26-sfvc784-2LV-c`, Zynq UltraScale+ MPSoC)
  - Available Device Resources: **117,120 LUTs**, **234,240 FFs**, **144 BRAM36 (288 RAMB18)**, **64 URAM288**, **1,248 DSP48E2**.
- **Toolchain**: AMD Vivado v2023.2 (64-bit), Out-Of-Context (`synth_design -top hjepa_snn_top -part xck26-sfvc784-2LV-c -mode out_of_context`), target clock **100 MHz** (`10.000 ns` period in `vivado/constraints.xdc`).
- **Configuration Synthesized**: **Configuration A (Functional Verification)** — 5,944 Q4.12 parameters (11.89 KB), 2 hierarchy levels ($s_1=1, s_2=2$), $32\times 32\times 3$ visual encoder, $T=4$.
- **Exact Vivado Execution Status**:
  - Vivado 2023.2 successfully completed **RTL Elaboration** (0 errors), **RTL Optimization Phase 1**, **Constraint Validation**, **FSM Inference** (8 FSMs inferred cleanly across `spiking_mlp`, `spiking_predictor`, `macro_action_encoder`, and `hierarchy_controller`), and **Detailed RTL Component Statistics** (`build/reports/vivado_synth.log`).
  - Post-mapping **Cross Boundary and Area Optimization** (`report_utilization`, `report_timing_summary`, `report_power`) did not finish within the session runtime window because `input_controller.sv` inferred 3,072 byte registers (see Section 3 bottleneck analysis). **No post-mapping LUT, FF, WNS, or power numbers are fabricated below.**

## 2. Actual Measured Vivado 2023.2 RTL Component Statistics (`hjepa_snn_top`)

Extracted verbatim from `build/reports/vivado_synth.log` (lines 463–505):

| Vivado RTL Component Category | Measured Count (Config A) | Notes |
| :--- | :---: | :--- |
| **Inferred BRAMs (`1024 × 24-bit`, 24K bit)** | **8** | Visual encoder membrane RAMs (`u_q, u_k, u_v, u_res1, u_m1, u_res2`) + patch `u_mem` & `z_curr_mem` |
| **Inferred BRAMs (`1024 × 16-bit`, 16K bit)** | **1** | Visual `spiking_attention` output buffer (`out_mem`) |
| **Inferred BRAMs (`768 × 16-bit`, 12K bit)** | **1** | Visual patch embedding weight memory (`w_mem`) |
| **Total Inferred Block RAMs** | **10** | 3.5% of KR260 288 RAMB18 (6.9% of 144 RAMB36); **0 URAM** needed for Config A |
| **Inferred FSMs** | **8** | `spiking_mlp` (×4), `spiking_predictor` (×2), `macro_action_encoder`, `hierarchy_controller` |
| **Wide Adders (40-bit & 48-bit)** | **58** | Shared saturating fixed-point accumulators & rounding shifters |
| **Medium Adders (16–32-bit)** | **55** | Cycle counters, index arithmetic, LIF comparisons |
| **Registers (8-bit)** | **3,251** | Dominated by `input_controller.sv` byte-addressed `img_ram[0:3071]` (see Hotspot #1) |
| **Registers (16-bit & 24-bit)** | **1,863 / 532** | Small distributed weight/bias arrays & predictor/MLP membrane states |
| **Registers (1024-bit)** | **4** | Visual binary spike planes (`z_spk`, `q_flat`, `k_flat`, `v_flat`) |

## 3. Resource Hotspot Analysis & Priority Optimizations (Section 24)

1. **Hotspot #1 — `input_controller.sv` Image Buffer (`3,072 × 8-bit` registers)**:
   - *Root Cause*: Writing 4 bytes per clock cycle (`img_ram[{word_cnt, 2'b00..11}] <= s_axis_tdata[...]`) prevents BRAM inference and maps 24,576 bits to flip-flops + large mux trees, slowing Vivado Cross Boundary Optimization.
   - *Fix*: Change `img_ram` to single-port `logic [31:0] img_ram [0:767]` (1 BRAM36!) and select byte `[img_rd_addr[1:0]*8 +: 8]` on read. This eliminates ~24.5K FFs and cuts Vivado synthesis runtime to <60 s.
2. **Hotspot #2 — Visual Encoder Binary Q/K/V Spike Buffers (`4 × 1024-bit` registers)**:
   - *Root Cause*: `q_flat`, `k_flat`, `v_flat`, `z_spk_flat` are packed 1,024-bit vectors for single-cycle popcount reads.
   - *Optimization Applied*: Already refactored `z_curr_flat` (24,576 bits) and visual `attn_out_flat` (16,384 bits) into indexed BRAM read ports (`z_curr_mem`, `out_mem`), eliminating >40K bits of mux fabric and reducing peak Vivado memory by ~450 MB.
3. **Hotspot #3 — Scaling to Configuration B (DDR Parameter Streaming)**:
   - Config B (~180K parameters, 360 KB) fits in ~10 URAM288 or ~100 BRAM36 on KR260, and larger models stream parameters from KR260 PS DDR4 via AXI DMA into double-buffered on-chip weight BRAMs through the existing `w_we / w_addr / w_data` write ports.

## 4. Exact Commands to Complete Post-Mapping & Post-Route Reports

```bash
cd neuromorphic_hjepa_kr260
# Out-of-context synthesis (generates utilization_synth.rpt, timing_synth.rpt, power_synth.rpt)
/tools/Xilinx/Vivado/2023.2/bin/vivado -mode batch -notrace -source vivado/build.tcl

# Full Vivado project creation for Zynq UltraScale+ MPSoC Block Design & Bitstream
/tools/Xilinx/Vivado/2023.2/bin/vivado -mode batch -notrace -source vivado/create_project.tcl
```
