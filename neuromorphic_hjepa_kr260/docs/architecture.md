# Neuromorphic H-JEPA Architecture — AMD Kria KR260

## 1. System Overview

This project implements an inference-only, hierarchical Spiking Neural Network (SNN) inspired by H-JEPA on the **AMD Kria KR260 Robotics Starter Kit** (Zynq UltraScale+ MPSoC `xck26-sfvc784-2LV-c`, 100 MHz PL clock).

```text
                    INPUT INTERFACE (AXI4-Stream, 777 words/frame)
                                       |
              +------------------------+------------------------+
              |                        |                        |
       RGB Image (32x32x3)     Proprioception (13)       Commanded Action (3)
        Rate Coded (T steps)    Signed Current (Q4.12)    Signed Current (Q4.12)
              |                        |                        |
              v                        v                        v
   spiking_visual_encoder       proprio_encoder       primitive_action_encoder
     (64x16 -> Attn -> 8)       (13 -> 16 -> 8)           (3 -> 8 -> 8)
              |                        |                        |
              +------------+-----------+                        |
                           v                                    |
                     latent_fusion (16 -> 8)                    |
                           | z^(1)                              | z_a^(1)
             +-------------+-------------+                      |
             |                           |                      |
          LEVEL 1 (stride s1=1)       LEVEL 2 (stride s2=2)     |
             |                           |                      |
       temporal_memory (L1)      hierarchical_state_encoder     |
       spiking_predictor (L1)      macro_action_encoder (ALIF) <+
             |                   temporal_memory (L2)
       L1 Rollout (1..H)         spiking_predictor (L2)
             |                     L2 Rollout (1..H)
             +-------------+-------------+
                           v
                  output_controller (AXI4-Stream Master)
                           |
                     HOST PLANNER (ARM Cortex-A53 PS)
                           |
                   SAFETY CONTROLLER -> MECANUM ROBOT
```

## 2. Configurations: Synthesized (Config A) vs. Scalable Research (Config B)

| Parameter | Config A (Synthesized & Verified) | Config B (Scalable Research Target) |
| :--- | :---: | :---: |
| Target Device | AMD Kria KR260 (`xck26-sfvc784-2LV-c`) | KR260 + PS DDR Weight Streaming |
| SNN Simulation Steps ($T$) | 4 (runtime configurable 1..16) | 8 |
| Input Image / Patch | $32 \times 32 \times 3$, $4 \times 4$ (64 patches) | $64 \times 64 \times 3$, $8 \times 8$ (64 patches) |
| Visual Channels / Blocks | 16 ch, 1 block | 64 ch, 2 blocks |
| Visual / Proprio / Fused Latent | 8 / 8 / 8 (Q4.12) | 32 / 32 / 32 (Q4.12) |
| Proprioception Input Dim | 13 (`[vx,vy,w,ax,ay,az,wx,wy,wz,v1..v4]`) | 13+ (parameterized) |
| Action Input Dim | 3 (`[vx_cmd, vy_cmd, w_cmd]`) | 7 (with target wheel velocities) |
| Hierarchy Levels & Strides | 2 levels ($s_1=1, s_2=2$) | 3 levels ($s_1=1, s_2=2, s_3=4$) |
| Predictor Context / $D_{model}$ / $D_{ff}$ | 4 / 8 / 16 (1 head, 1 block) | 16 / 32 / 64 (4 heads, 2 blocks) |
| Total Parameters | 5,944 (11.89 KB, on-chip BRAM/DistRAM) | ~180K (BRAM/URAM + PS DDR stream) |

## 3. Module Inventory & Dataflow

- **Common Arithmetic (`rtl/common/`)**: `fixed_point_pkg.sv`, `saturating_add.sv`, `fixed_multiplier.sv` — shared fixed-point primitives with zero implicit truncation.
- **Neuron Engines (`rtl/neuron/`)**: `lif_neuron.sv` (subtractive reset LIF), `alif_neuron.sv` (adaptive threshold ALIF), `neuron_array.sv` (time-multiplexed shared datapath).
- **Encoders (`rtl/encoder/`)**: `input_encoder.sv` (signed current & deterministic rate coding), `spiking_patch_embedding.sv`, `spiking_visual_encoder.sv`, `proprio_encoder.sv`, `primitive_action_encoder.sv`, `macro_action_encoder.sv` (recurrent ALIF), `latent_fusion.sv` (elaboration-checked concatenation).
- **Attention (`rtl/attention/`)**: `causal_mask.sv`, `attention_accumulator.sv` (LUT-only binary QK popcount), `spiking_attention.sv` (multi-head causal/non-causal spike attention).
- **Predictor (`rtl/predictor/`)**: `spiking_mlp.sv`, `spiking_residual.sv` (current-domain residual), `action_modulation.sv` (action-conditioned current replacement for AdaLN), `spiking_predictor.sv`.
- **Hierarchy (`rtl/hierarchy/`)**: `hierarchical_state_encoder.sv`, `temporal_memory.sv` (dual observed/working rollout buffers), `hierarchy_controller.sv` (scheduler + cycle counters), `hierarchical_model.sv`.
- **Interfaces (`rtl/interface/` & top)**: `axi_control.sv` (AXI4-Lite slave), `input_controller.sv` (AXI4-Stream frame guard), `output_controller.sv` (AXI4-Stream stable hold), `hjepa_snn_top.sv`.

## 4. Extensibility to Level 3

Adding a third hierarchy level ($s_3 = 4$) requires no datapath redesign: instantiate one additional `hierarchical_state_encoder`, `macro_action_encoder`, `temporal_memory`, and `spiking_predictor` with `PREFIX="parameters/mock_weights/pred_l3"` and extend `hierarchy_controller.sv` with a stride-4 scheduling state.

## 5. Explicit Non-Equivalences & Disclaimers

1. **Mock Parameters**: Weights in `parameters/mock_weights/` are generated deterministically (`SEED=42`) using Xavier uniform initialization quantized to Q4.12 for RTL hardware verification only. They do **not** represent a trained world model.
2. **Binary Spike Attention**: `spiking_attention.sv` implements custom binary QK popcount overlap with exact integer normalization inspired by SDSA; it is not an exact reproduction of canonical SDSA.
3. **Action-Conditioned Current Modulation**: Replaces continuous AdaLN with additive current $I_{mod} = I_{attn} + (a_t W_g + b_g)$; not mathematically identical to AdaLN.
4. **Macro-Action Encoder**: Uses a recurrent ALIF SNN to aggregate lower-level action embeddings rather than a continuous one-layer Transformer.
5. **Planner Excluded**: Motion planning runs on the KR260 ARM Cortex-A53 host processor; only SNN world-model inference resides on the FPGA fabric.
