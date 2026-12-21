# Verification & Performance Report

## 1. Executive Summary

All **10 out of 10** self-checking SystemVerilog testbenches compiled and passed with **0 bit mismatches (0-LSB maximum absolute deviation)** against the independent Python fixed-point golden reference (`reference/`).

- **Simulator**: Icarus Verilog 11.0 (`iverilog -g2012` / `vvp`)
- **Golden Reference**: Independent Python 3.13 implementation (`reference/inference.py`), `SEED = 42` deterministic mock weights & 6 Mecanum robot trajectories (`datasets/expected_outputs.json`).
- **Disclaimer**: Verification establishes bit-exact hardware-to-reference mathematical fidelity on deterministic mock weights; it does **not** claim that mock weights constitute a trained world model.

## 2. Testbench Verification Matrix

| # | Testbench | Scope & Required Cases Covered (Sec. 21) | Vectors / Cases | Bit Mismatches | Measured Cycles | Latency @ 100 MHz | Status |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `tb_lif_neuron.sv` | No input, subthreshold, threshold crossing, repeated firing, leak decay, clear/init, +/- saturation, negative current, multi-spike sum | 19 | **0** | 19 (1/step) | 10 ns/step | **PASS** |
| 2 | `tb_alif_neuron.sv` | Adaptive threshold growth/decay, explicit update ordering, saturation, clear/init | 11 | **0** | 11 (1/step) | 10 ns/step | **PASS** |
| 3 | `tb_spiking_mlp.sv` | All-zero, single active, max pos, max neg, deterministic random, repeated input; both Rate (mode 0) & Membrane (mode 1) readouts | 14 | **0** | 1,450 avg | 14.50 µs | **PASS** |
| 4 | `tb_spiking_attention.sv` | All-zero Q/K/V, single match, multi-match, causal masking, empty row, max accumulation, multi-head ($H=2$) | 7 | **0** | 194 (N=4,D=8) | 1.94 µs | **PASS** |
| 5 | `tb_proprio_encoder.sv` | 13-dim signed proprioceptive features ($13\to 16\to 8$ LIF MLP), mode 0 & 1 | 14 | **0** | 1,450 | 14.50 µs | **PASS** |
| 6 | `tb_action_encoder.sv` | Primitive action ($3\to 8\to 8$: zero, +fwd, -rev, lateral, diagonal) + Recurrent ALIF Macro-Action ($K=2$, $8\to 8$) | 5 + 1 | **0** | 426 / 1,098 | 4.26 / 10.98 µs | **PASS** |
| 7 | `tb_hierarchical_state_encoder.sv` | Stride-2 temporal gating (tick 0 sampled, tick 1 skipped immediately) + 2-layer LIF MLP | 2 ticks | **0** | 586 (active) | 5.86 µs | **PASS** |
| 8 | `tb_spiking_predictor.sv` | 1-step & 3-step autoregressive rollout with zero/+fwd/lateral action transitions, causal mask, action modulation | 3 rollout steps | **0** | 14,646 total | 146.46 µs | **PASS** |
| 9 | `tb_visual_encoder.sv` | Full $32\times 32\times 3$ RGB rate-coded patch embed ($64\times 16$), attention, residuals, MLP, global readout, projector ($16\to 16\to 8$) | Full image | **0** | 851,605 | 8.516 ms | **PASS** |
| 10 | `tb_hierarchical_model.sv` | Full `hjepa_snn_top` (AXI4-Lite + AXI4-Stream), invalid premature `TLAST` rejection, 3 back-to-back ticks (L1+L2, L1-only, L1+L2), horizon=2 rollout | 3 full frames + err | **0** | 860,704–873,361 | 8.61–8.73 ms | **PASS** |

## 3. Timing, Latency & Throughput Breakdown (@ 100 MHz, $T=4$, Horizon $H=2$)

Hardware cycle counters read back from `PERF_CYC_*` AXI4-Lite registers during `tb_hierarchical_model.sv`:

| Inference Tick | L2 Updated? | Sensory Encoders + Fusion | Level 1 Predictor (H=2) | Level 2 (State + Macro + Pred H=2) | Total PL Core Cycles | PL Core Latency (100 MHz) | AXI-Stream I/O (777+37 w) | Full System Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tick 0 ($N=1\to 2$) | Yes | 852,161 (8.522 ms) | 6,251 (62.51 µs) | 7,937 (79.37 µs) | **866,353** | **8.664 ms** | 8.14 µs | **8.672 ms** |
| Tick 1 ($N=2\to 3$) | No (stride 2) | 852,161 (8.522 ms) | 8,539 (85.39 µs) | 2 (0.02 µs) | **860,704** | **8.607 ms** | 8.14 µs | **8.615 ms** |
| Tick 2 ($N=3\to 4$) | Yes | 852,161 (8.522 ms) | 10,971 (109.71 µs) | 10,225 (102.25 µs) | **873,361** | **8.734 ms** | 8.14 µs | **8.742 ms** |

### Latency Distinction & Real-Time Robot Loop Analysis (Section 23)
- **Predictor & Hierarchy Core Latency**: **0.063–0.212 ms** (sub-millisecond) for both L1 and L2 causal predictors + autoregressive 2-step rollout + ALIF macro-action encoding.
- **Visual Encoder Bottleneck**: **8.516 ms** (97.6% of total PL cycles) because the compact time-multiplexed visual engine runs 1 MAC/popcount lane serially over 64 spatial patches $\times$ 16 channels $\times$ $T=4$ steps (212,901 cycles per simulation step). Unrolling the visual encoder by $4\times$ or $8\times$ in channels directly reduces full-pipeline latency to ~2.2 ms or ~1.2 ms.
- **Full Configured Pipeline**: **8.734 ms** worst-case PL core latency (**114.5 inferences/sec** throughput), comfortably inside the **20.0 ms (50 Hz)** Mecanum robot physical control loop ($2.29\times$ timing margin).
- **Live KR260 ARM Cortex-A53 PS Comparison**: Running the exact Python golden reference on the target KR260 PS (`ubuntu@10.42.0.102`) measured **3,318.20 ms** per step — the KR260 PL accelerator achieves a **383× speedup** over the PS Python reference while guaranteeing deterministic cycle-accurate latency.
