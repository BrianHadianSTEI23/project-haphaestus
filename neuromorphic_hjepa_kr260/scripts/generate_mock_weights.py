#!/usr/bin/env python3
"""
Deterministic Mock Weight & Parameter Generator (Section 17).
SEED = 42, Glorot/Xavier fan-in-aware uniform initialization quantized to Q4.12.
Exports:
  - parameters/mock_weights/*.mem   (Verilog $readmemh hex files)
  - parameters/mock_model_manifest.json (complete architecture, dims, formats, SHA-256)
  - datasets/neuron_test_vectors.mem (deterministic LIF/ALIF test vectors for tb_lif/tb_alif)

NOTE: Mock parameters are for hardware/RTL functional verification only.
      They do NOT constitute a trained world model.
"""

from __future__ import annotations
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reference.fixed_point import (
    float_to_q4_12,
    float_to_q8_16,
    float_to_uq0_16,
    to_hex_signed,
)
from reference.lif_neuron import LIFNeuron
from reference.alif_neuron import ALIFNeuron

SEED = 42

# =============================================================================
# Configuration A (Functional Verification & KR260 Synthesized Core)
# =============================================================================
CONFIG_A = {
    "name": "ConfigA_Functional_KR260",
    "T_STEPS": 4,
    "IMG_H": 32,
    "IMG_W": 32,
    "IMG_C": 3,
    "PATCH_P": 4,
    "N_PATCHES": 64,        # (32/4) * (32/4)
    "VIS_CH": 16,
    "VIS_BLOCKS": 1,
    "VIS_LATENT_DIM": 8,
    "PROPRIO_DIM": 13,
    "PROPRIO_HIDDEN": 16,
    "PROPRIO_LATENT_DIM": 8,
    "LATENT_DIM": 8,        # Fused latent z^(1)
    "ACTION_DIM": 3,        # Primitive [vx, vy, omega] (extensible to 7)
    "ACTION_HIDDEN": 8,
    "ACT_LATENT_DIM": 8,
    "MACRO_WINDOW_K": 2,
    "NUM_LEVELS": 2,        # Configurable; 3rd level adds stride=4 cleanly
    "STRIDES": [1, 2],
    "PRED_CTX_LEN": 4,
    "PRED_D_MODEL": 8,
    "PRED_D_FF": 16,
    "PRED_HEADS": 1,
    "PRED_BLOCKS": 1,
    "DEFAULT_LEAK_UQ0_16": float_to_uq0_16(0.875),   # 57344
    "DEFAULT_VTH_Q8_16": float_to_q8_16(0.5),        # 32768
    "ALIF_BETA_U_UQ0_16": float_to_uq0_16(0.875),    # 57344
    "ALIF_BETA_B_UQ0_16": float_to_uq0_16(0.875),    # 57344
    "ALIF_V0_Q8_16": float_to_q8_16(0.5),            # 32768
    "ALIF_RHO_Q4_12": float_to_q4_12(0.25),          # 1024
}

# =============================================================================
# Configuration B (Scalable Research Parameterization - Documented Target)
# =============================================================================
CONFIG_B = {
    "name": "ConfigB_Scalable_Research",
    "T_STEPS": 8,
    "IMG_H": 64,
    "IMG_W": 64,
    "IMG_C": 3,
    "PATCH_P": 8,
    "N_PATCHES": 64,
    "VIS_CH": 64,
    "VIS_BLOCKS": 2,
    "VIS_LATENT_DIM": 32,
    "PROPRIO_DIM": 13,
    "PROPRIO_HIDDEN": 64,
    "PROPRIO_LATENT_DIM": 32,
    "LATENT_DIM": 32,
    "ACTION_DIM": 7,
    "ACTION_HIDDEN": 32,
    "ACT_LATENT_DIM": 32,
    "MACRO_WINDOW_K": 4,
    "NUM_LEVELS": 3,
    "STRIDES": [1, 2, 4],
    "PRED_CTX_LEN": 16,
    "PRED_D_MODEL": 32,
    "PRED_D_FF": 64,
    "PRED_HEADS": 4,
    "PRED_BLOCKS": 2,
}


def xavier_q4_12(rng: np.random.Generator, rows: int, cols: int, gain: float = 1.2) -> np.ndarray:
    """Fan-in/fan-out aware Xavier uniform initialization quantized to Q4.12."""
    limit = gain * math.sqrt(6.0 / float(rows + cols))
    w_f = rng.uniform(-limit, limit, size=(rows, cols))
    w_q = np.vectorize(float_to_q4_12)(w_f).astype(np.int32)
    return w_q


def bias_q4_12(rng: np.random.Generator, size: int, scale: float = 0.15) -> np.ndarray:
    b_f = rng.uniform(-scale, scale, size=(size,))
    return np.vectorize(float_to_q4_12)(b_f).astype(np.int32)


def sinusoidal_pos_q4_12(n_pos: int, d_model: int, scale: float = 0.25) -> np.ndarray:
    """Deterministic precomputed sinusoidal positional encoding quantized to Q4.12."""
    pe = np.zeros((n_pos, d_model), dtype=np.int32)
    for pos in range(n_pos):
        for i in range(d_model):
            denom = 10000.0 ** ((2 * (i // 2)) / float(max(1, d_model)))
            val = math.sin(pos / denom) if (i % 2 == 0) else math.cos(pos / denom)
            pe[pos, i] = float_to_q4_12(val * scale)
    return pe


def write_mem_file(path: Path, arr: np.ndarray, bits: int = 16) -> str:
    """Write flattened array as hex lines for Verilog $readmemh and return SHA-256."""
    flat = arr.flatten()
    lines = [to_hex_signed(int(v), bits) for v in flat]
    content = "\n".join(lines) + "\n"
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def generate_all() -> dict:
    rng = np.random.default_rng(SEED)
    wdir = ROOT / "parameters" / "mock_weights"
    wdir.mkdir(parents=True, exist_ok=True)
    cfg = CONFIG_A

    tensors: dict[str, tuple[np.ndarray, str, int]] = {}

    # 1. Visual Encoder (Section 7)
    patch_in = cfg["PATCH_P"] * cfg["PATCH_P"] * cfg["IMG_C"]  # 48
    vc = cfg["VIS_CH"]                                         # 16
    vl = cfg["VIS_LATENT_DIM"]                                 # 8
    tensors["vis_patch_w"] = (xavier_q4_12(rng, vc, patch_in), "Q4.12", 16)
    tensors["vis_patch_b"] = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_pos_enc"] = (sinusoidal_pos_q4_12(cfg["N_PATCHES"], vc, 0.2), "Q4.12", 16)
    tensors["vis_attn_wq"] = (xavier_q4_12(rng, vc, vc), "Q4.12", 16)
    tensors["vis_attn_bq"] = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_attn_wk"] = (xavier_q4_12(rng, vc, vc), "Q4.12", 16)
    tensors["vis_attn_bk"] = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_attn_wv"] = (xavier_q4_12(rng, vc, vc), "Q4.12", 16)
    tensors["vis_attn_bv"] = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_mlp_w1"]  = (xavier_q4_12(rng, vc, vc), "Q4.12", 16)
    tensors["vis_mlp_b1"]  = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_mlp_w2"]  = (xavier_q4_12(rng, vc, vc), "Q4.12", 16)
    tensors["vis_mlp_b2"]  = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_proj_w1"] = (xavier_q4_12(rng, vc, vc), "Q4.12", 16)
    tensors["vis_proj_b1"] = (bias_q4_12(rng, vc, 0.1), "Q4.12", 16)
    tensors["vis_proj_w2"] = (xavier_q4_12(rng, vl, vc), "Q4.12", 16)
    tensors["vis_proj_b2"] = (bias_q4_12(rng, vl, 0.1), "Q4.12", 16)

    # 2. Proprioceptive Encoder (Section 8): 13 -> 16 -> 8
    pd, ph, pl = cfg["PROPRIO_DIM"], cfg["PROPRIO_HIDDEN"], cfg["PROPRIO_LATENT_DIM"]
    tensors["proprio_w1"] = (xavier_q4_12(rng, ph, pd), "Q4.12", 16)
    tensors["proprio_b1"] = (bias_q4_12(rng, ph, 0.1), "Q4.12", 16)
    tensors["proprio_w2"] = (xavier_q4_12(rng, pl, ph), "Q4.12", 16)
    tensors["proprio_b2"] = (bias_q4_12(rng, pl, 0.1), "Q4.12", 16)

    # 3. Multimodal Latent Fusion (Section 9): (8+8=16) -> 8
    ld = cfg["LATENT_DIM"]
    tensors["fusion_w"] = (xavier_q4_12(rng, ld, vl + pl), "Q4.12", 16)
    tensors["fusion_b"] = (bias_q4_12(rng, ld, 0.1), "Q4.12", 16)

    # 4. Primitive Action Encoder (Section 10): 3 -> 8 -> 8
    ad, ah, al = cfg["ACTION_DIM"], cfg["ACTION_HIDDEN"], cfg["ACT_LATENT_DIM"]
    tensors["prim_act_w1"] = (xavier_q4_12(rng, ah, ad), "Q4.12", 16)
    tensors["prim_act_b1"] = (bias_q4_12(rng, ah, 0.1), "Q4.12", 16)
    tensors["prim_act_w2"] = (xavier_q4_12(rng, al, ah), "Q4.12", 16)
    tensors["prim_act_b2"] = (bias_q4_12(rng, al, 0.1), "Q4.12", 16)

    # 5. Macro Action Encoder (Section 11, Recurrent ALIF): 8 -> 8 (input + recurrent)
    tensors["macro_act_win"]  = (xavier_q4_12(rng, al, al), "Q4.12", 16)
    tensors["macro_act_wrec"] = (xavier_q4_12(rng, al, al, gain=0.6), "Q4.12", 16)
    tensors["macro_act_b"]    = (bias_q4_12(rng, al, 0.1), "Q4.12", 16)

    # 6. Hierarchical State Encoder Level 2 (Section 12): 8 -> 8 -> 8
    tensors["l2_state_w1"] = (xavier_q4_12(rng, ld, ld), "Q4.12", 16)
    tensors["l2_state_b1"] = (bias_q4_12(rng, ld, 0.1), "Q4.12", 16)
    tensors["l2_state_w2"] = (xavier_q4_12(rng, ld, ld), "Q4.12", 16)
    tensors["l2_state_b2"] = (bias_q4_12(rng, ld, 0.1), "Q4.12", 16)

    # 7. Hierarchical Causal Predictors (Section 13) - Separate parameter sets per level!
    dm, dff, ctx = cfg["PRED_D_MODEL"], cfg["PRED_D_FF"], cfg["PRED_CTX_LEN"]
    for lvl in range(1, cfg["NUM_LEVELS"] + 1):
        p = f"pred_l{lvl}"
        tensors[f"{p}_win"]    = (xavier_q4_12(rng, dm, ld), "Q4.12", 16)
        tensors[f"{p}_bin"]    = (bias_q4_12(rng, dm, 0.1), "Q4.12", 16)
        tensors[f"{p}_pos"]    = (sinusoidal_pos_q4_12(ctx, dm, 0.2), "Q4.12", 16)
        tensors[f"{p}_wq"]     = (xavier_q4_12(rng, dm, dm), "Q4.12", 16)
        tensors[f"{p}_bq"]     = (bias_q4_12(rng, dm, 0.1), "Q4.12", 16)
        tensors[f"{p}_wk"]     = (xavier_q4_12(rng, dm, dm), "Q4.12", 16)
        tensors[f"{p}_bk"]     = (bias_q4_12(rng, dm, 0.1), "Q4.12", 16)
        tensors[f"{p}_wv"]     = (xavier_q4_12(rng, dm, dm), "Q4.12", 16)
        tensors[f"{p}_bv"]     = (bias_q4_12(rng, dm, 0.1), "Q4.12", 16)
        tensors[f"{p}_wg"]     = (xavier_q4_12(rng, dm, al), "Q4.12", 16)
        tensors[f"{p}_bg"]     = (bias_q4_12(rng, dm, 0.1), "Q4.12", 16)
        tensors[f"{p}_ff_w1"]  = (xavier_q4_12(rng, dff, dm), "Q4.12", 16)
        tensors[f"{p}_ff_b1"]  = (bias_q4_12(rng, dff, 0.1), "Q4.12", 16)
        tensors[f"{p}_ff_w2"]  = (xavier_q4_12(rng, dm, dff), "Q4.12", 16)
        tensors[f"{p}_ff_b2"]  = (bias_q4_12(rng, dm, 0.1), "Q4.12", 16)
        tensors[f"{p}_wout"]   = (xavier_q4_12(rng, ld, dm), "Q4.12", 16)
        tensors[f"{p}_bout"]   = (bias_q4_12(rng, ld, 0.1), "Q4.12", 16)

    manifest_tensors = {}
    total_params = 0
    for name, (arr, fmt, bits) in tensors.items():
        fpath = wdir / f"{name}.mem"
        sha = write_mem_file(fpath, arr, bits=bits)
        count = int(arr.size)
        total_params += count
        manifest_tensors[name] = {
            "shape": list(arr.shape),
            "count": count,
            "format": fmt,
            "bits": bits,
            "path": f"parameters/mock_weights/{name}.mem",
            "sha256": sha,
        }

    manifest = {
        "disclaimer": (
            "Deterministic mock weights (SEED=42) for RTL/FPGA hardware verification ONLY. "
            "Do NOT interpret these weights as a trained world model."
        ),
        "seed": SEED,
        "initialization": "Glorot/Xavier uniform quantized to Q4.12",
        "synthesized_config": CONFIG_A,
        "scalable_research_config": CONFIG_B,
        "total_parameters": total_params,
        "total_weight_bytes": total_params * 2,
        "neuron_parameters": {
            "lif_leak_uq0_16": cfg["DEFAULT_LEAK_UQ0_16"],
            "lif_threshold_q8_16": cfg["DEFAULT_VTH_Q8_16"],
            "alif_beta_u_uq0_16": cfg["ALIF_BETA_U_UQ0_16"],
            "alif_beta_b_uq0_16": cfg["ALIF_BETA_B_UQ0_16"],
            "alif_v0_q8_16": cfg["ALIF_V0_Q8_16"],
            "alif_rho_q4_12": cfg["ALIF_RHO_Q4_12"],
            "initial_membrane_q8_16": 0,
        },
        "tensors": manifest_tensors,
    }

    manifest_path = ROOT / "parameters" / "mock_model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Also save numpy .npz archive for fast Python loading
    np.savez(wdir / "mock_weights.npz", **{k: v[0] for k, v in tensors.items()})

    # Generate Milestone 1 golden neuron test vectors for tb_lif_neuron & tb_alif_neuron
    generate_neuron_vectors()

    print(f"[generate_mock_weights] Generated {len(tensors)} tensors ({total_params} params, {total_params*2} bytes).")
    print(f"[generate_mock_weights] Manifest written to {manifest_path}")
    return manifest


def generate_neuron_vectors() -> None:
    """Produce deterministic golden test vectors covering all Section 21 neuron test cases."""
    ds_dir = ROOT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)

    # LIF test sequence covering:
    # 1. No input, 2. Subthreshold, 3. Single threshold crossing, 4. Repeated firing,
    # 5. Leakage decay, 6. Clear/Reset, 7. Saturation (+max & -min), 8. Negative current,
    # 9. Multiple simultaneous spikes (large sum current)
    lif_cases = [
        # (clear, init_u, current, leak, vth, desc)
        (1, 0,         0,        57344, 65536, "clear_zero"),
        (0, 0,         0,        57344, 65536, "no_input"),
        (0, 0,         20000,    57344, 65536, "subthreshold_1"),
        (0, 0,         20000,    57344, 65536, "subthreshold_2"),
        (0, 0,         40000,    57344, 65536, "threshold_crossing"),
        (0, 0,         70000,    57344, 65536, "repeated_fire_1"),
        (0, 0,         70000,    57344, 65536, "repeated_fire_2"),
        (0, 0,         0,        32768, 65536, "leak_half_1"),
        (0, 0,         0,        32768, 65536, "leak_half_2"),
        (1, 16384,     0,        57344, 65536, "clear_nonzero_init"),
        (0, 0,        -30000,    57344, 65536, "negative_current_1"),
        (0, 0,        -50000,    57344, 65536, "negative_current_2"),
        (0, 0,         8388607,  65535, 65536, "sat_pos_1"),
        (0, 0,         8388607,  65535, 65536, "sat_pos_2"),
        (1, 0,         0,        57344, 65536, "clear_before_neg_sat"),
        (0, 0,        -8388608,  65535, 65536, "sat_neg_1"),
        (0, 0,        -8388608,  65535, 65536, "sat_neg_2"),
        (1, 0,         0,        57344, 65536, "clear_multi_spike"),
        (0, 0,         196608,   57344, 65536, "multi_simultaneous_spikes"),
    ]
    lif = LIFNeuron()
    lif_lines = []
    for clear, init_u, curr, leak, vth, _ in lif_cases:
        res = lif.step(curr, leak_factor=leak, threshold=vth, clear_state=bool(clear), membrane_init=init_u)
        # Format: clear(1) init_u(6hex) curr(6hex) leak(4hex) vth(6hex) exp_spk(1) exp_u(6hex) exp_ovf(1)
        lif_lines.append(
            f"{clear} {to_hex_signed(init_u, 24)} {to_hex_signed(curr, 24)} "
            f"{leak & 0xFFFF:04X} {to_hex_signed(vth, 24)} "
            f"{res.spike_out} {to_hex_signed(res.membrane_out, 24)} {res.overflow_flag}"
        )
    (ds_dir / "lif_golden_vectors.txt").write_text("\n".join(lif_lines) + "\n", encoding="utf-8")

    # ALIF test sequence
    alif_cases = [
        (1, 0,        0,      57344, 57344, 65536, 1024),
        (0, 0,        70000,  57344, 57344, 65536, 1024),  # fires -> b increases next step
        (0, 0,        70000,  57344, 57344, 65536, 1024),  # higher effective threshold!
        (0, 0,        70000,  57344, 57344, 65536, 1024),
        (0, 0,        70000,  57344, 57344, 65536, 1024),
        (0, 0,        0,      57344, 32768, 65536, 1024),  # adaptive threshold decays
        (0, 0,        0,      57344, 32768, 65536, 1024),
        (0, 0,        -40000, 57344, 57344, 65536, 1024),
        (0, 0,        8388607,65535, 65535, 65536, 2048),  # saturation
        (1, 8192,     0,      57344, 57344, 65536, 1024),  # clear with init
        (0, 0,        60000,  57344, 57344, 65536, 1024),
    ]
    alif = ALIFNeuron()
    alif_lines = []
    for clear, init_u, curr, bu, bb, v0, rho in alif_cases:
        res = alif.step(curr, beta_u=bu, beta_b=bb, v_base=v0, rho=rho, clear_state=bool(clear), membrane_init=init_u)
        alif_lines.append(
            f"{clear} {to_hex_signed(init_u, 24)} {to_hex_signed(curr, 24)} "
            f"{bu & 0xFFFF:04X} {bb & 0xFFFF:04X} {to_hex_signed(v0, 24)} {to_hex_signed(rho, 16)} "
            f"{res.spike_out} {to_hex_signed(res.membrane_out, 24)} "
            f"{to_hex_signed(res.adapt_trace_out, 24)} {to_hex_signed(res.eff_threshold_out, 24)} {res.overflow_flag}"
        )
    (ds_dir / "alif_golden_vectors.txt").write_text("\n".join(alif_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate_all()
