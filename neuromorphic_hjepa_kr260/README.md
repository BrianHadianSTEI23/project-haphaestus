# Neuromorphic H-JEPA Inference Accelerator — AMD Kria KR260

Synthesizable, inference-only hierarchical Spiking Neural Network (SNN) accelerator inspired by **H-JEPA**, targeting the **AMD Kria KR260 Robotics Starter Kit** (Zynq UltraScale+ MPSoC `xck26-sfvc784-2LV-c`, 100 MHz target clock).

> **Disclaimer**: All weights in `parameters/mock_weights/` are deterministic mock parameters (`SEED = 42`, Glorot/Xavier uniform quantized to Q4.12) generated for RTL hardware verification. They do **not** constitute a trained world model. Trained checkpoints can be dropped in without RTL modification via `scripts/export_weights.py`.

## Key Highlights

- **Exact Fixed-Point Datapath**: Shared specification across SystemVerilog (`rtl/common/fixed_point_pkg.sv`) and Python (`reference/fixed_point.py`) using signed `Q4.12` weights/latents, `Q8.16` membranes/thresholds, `UQ0.16` leak factors, and 40-bit `Q16.24` accumulators with round-half-toward-$+\infty$ and saturating arithmetic.
- **Complete Hierarchical SNN Pipeline**:
  - Compact SpikingResformer-inspired Visual Encoder ($32\times 32\times 3 \to 64$ patches $\times 16$ ch $\to 8$-dim latent) with rate coding, additive positional encoding, custom binary QK popcount attention, current-domain residuals, and LIF MLP.
  - Proprioceptive Encoder ($13 \to 16 \to 8$, signed current) + Multimodal Latent Fusion ($16 \to 8$).
  - Primitive Action Encoder ($3 \to 8 \to 8$) + Recurrent **ALIF** Macro-Action Aggregator ($K=2$, $8 \to 8$).
  - Two-Level Hierarchical Architecture (configurable to 3+ levels; strides $s_1=1, s_2=2$) with separate per-level Causal Spike-Driven Predictors, action-conditioned current modulation, and dual-buffer `temporal_memory.sv` supporting autoregressive rollout without overwriting observed history.
- **Standard FPGA Interfaces**: AXI4-Lite control/status/profiling/parameter-load slave + AXI4-Stream valid/ready input framing guard & stable output hold (`hjepa_snn_top.sv`).
- **Bit-Exact Verification**: 10 self-checking SystemVerilog testbenches verified bit-for-bit (0-LSB deviation) against an independent Python golden reference across 6 deterministic Mecanum robot scenarios.

## Quick Start

```bash
cd neuromorphic_hjepa_kr260

# 1. Generate deterministic mock weights, robot trajectories, and Python golden outputs
python3 scripts/generate_mock_weights.py
python3 scripts/generate_mock_robot_data.py
python3 reference/inference.py

# 2. Run all 10 self-checking RTL testbenches
bash scripts/run_all_tests.sh

# 3. Synthesize for AMD Kria KR260 in Vivado 2023.2
vivado -mode batch -notrace -source vivado/build.tcl
```

## Documentation Index

- [Architecture Specification](docs/architecture.md)
- [Mathematical Formulation](docs/mathematical_formulation.md)
- [Fixed-Point Specification](docs/fixed_point_specification.md)
- [AXI Register Map & Stream Protocol](docs/register_map.md)
- [Verification Report](docs/verification_report.md)
- [FPGA Resource & Timing Report](docs/resource_report.md)
- [KR260 Deployment Guide](docs/deployment_guide.md)
- [LaTeX Beamer Presentation (PDF)](presentation/neuromorphic_hjepa_kr260.pdf)
