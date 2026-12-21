#!/usr/bin/env python3
"""
End-to-End Golden Reference Inference & Module Vector Exporter (Section 19).
Runs the full Neuromorphic H-JEPA Python golden reference across mock robot
scenarios and exports:
  1. datasets/expected_outputs.json (all intermediate & full-model golden outputs)
  2. Module-level hex vector files for every self-checking Verilog testbench
     (MLP, Attention, Visual, Proprio, Action, Macro-Action, Hierarchical State,
      Predictor, and Full Hierarchical Model).
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reference.fixed_point import to_hex_signed
from reference.spiking_mlp import SpikingMLP
from reference.spiking_attention import binary_spike_attention
from reference.hierarchical_model import HierarchicalHJEPAModel


def load_weights_and_cfg() -> tuple[dict[str, np.ndarray], dict]:
    manifest = json.loads((ROOT / "parameters" / "mock_model_manifest.json").read_text(encoding="utf-8"))
    npz = np.load(ROOT / "parameters" / "mock_weights" / "mock_weights.npz")
    weights = {k: npz[k] for k in npz.files}
    return weights, manifest["synthesized_config"]


def export_module_vectors(weights: dict[str, np.ndarray], cfg: dict, sc_meta: dict, sc_imgs: np.ndarray) -> dict:
    ds_dir = ROOT / "datasets"
    T = cfg["T_STEPS"]
    leak = cfg["DEFAULT_LEAK_UQ0_16"]
    vth = cfg["DEFAULT_VTH_Q8_16"]
    intermediate = {}

    # 1. Layer-level MLP test cases (Section 21):
    #    all-zero, single active, max positive, max negative, deterministic random, repeated
    mlp = SpikingMLP(weights["proprio_w1"], weights["proprio_b1"], weights["proprio_w2"], weights["proprio_b2"], leak=leak, vth=vth)
    mlp_inputs = [
        ("all_zero",       [0] * 13),
        ("single_active",  [4096] + [0] * 12),
        ("max_positive",   [32767] * 13),
        ("max_negative",   [-32768] * 13),
        ("det_random_1",   sc_meta["steps"][0]["proprio_q4_12"]),
        ("det_random_2",   sc_meta["steps"][1]["proprio_q4_12"]),
        ("repeated_same",  sc_meta["steps"][1]["proprio_q4_12"]),
    ]
    mlp_lines = []
    mlp_records = []
    for name, vec in mlp_inputs:
        for mode in (0, 1):
            res = mlp.forward(vec, t_steps=T, in_is_spike=False, readout_mode=mode, clear_before=True)
            in_hex = " ".join(to_hex_signed(v, 16) for v in vec)
            out_hex = " ".join(to_hex_signed(v, 16) for v in res["output_q4_12"])
            mlp_lines.append(f"{mode} {in_hex} {out_hex}")
            mlp_records.append({"case": name, "readout_mode": mode, "output_q4_12": res["output_q4_12"], "spike_counts": res["spike_counts"]})
    (ds_dir / "mlp_golden_vectors.txt").write_text("\n".join(mlp_lines) + "\n", encoding="utf-8")
    intermediate["spiking_mlp"] = mlp_records

    # 2. Attention test cases (Section 21): N=4, D=8, causal=0/1, heads=1/2
    attn_cases = [
        ("all_zero",     0, 1, [[0]*8 for _ in range(4)], [[0]*8 for _ in range(4)], [[0]*8 for _ in range(4)]),
        ("single_match", 0, 1,
            [[1,0,0,0,0,0,0,0], [0]*8, [0]*8, [0]*8],
            [[0]*8, [1,0,0,0,0,0,0,0], [0]*8, [0]*8],
            [[0]*8, [1,0,1,0,1,0,1,0], [0]*8, [0]*8]),
        ("multi_match_noncausal", 0, 1,
            [[1,1,0,1,0,1,0,1], [0,1,1,0,1,0,1,0], [1,0,1,0,1,0,1,0], [1,1,1,1,0,0,0,0]],
            [[1,0,1,1,0,1,0,0], [0,1,1,0,1,1,0,1], [1,1,0,0,1,0,1,0], [0,0,1,1,1,1,0,1]],
            [[1,0,1,0,0,1,1,0], [0,1,0,1,1,0,0,1], [1,1,1,0,0,0,1,1], [0,0,1,1,1,1,0,0]]),
        ("causal_mask", 1, 1,
            [[1,1,0,1,0,1,0,1], [0,1,1,0,1,0,1,0], [1,0,1,0,1,0,1,0], [1,1,1,1,0,0,0,0]],
            [[1,0,1,1,0,1,0,0], [0,1,1,0,1,1,0,1], [1,1,0,0,1,0,1,0], [0,0,1,1,1,1,0,1]],
            [[1,0,1,0,0,1,1,0], [0,1,0,1,1,0,0,1], [1,1,1,0,0,0,1,1], [0,0,1,1,1,1,0,0]]),
        ("empty_row_causal", 1, 1,
            [[0]*8, [1,0,0,0,0,0,0,0], [0,1,0,0,0,0,0,0], [0,0,1,0,0,0,0,0]],
            [[1,1,1,1,1,1,1,1], [0]*8, [0,1,0,0,0,0,0,0], [0,0,1,0,0,0,0,0]],
            [[1,1,0,0,1,1,0,0], [1,1,1,1,1,1,1,1], [0,1,0,1,0,1,0,1], [1,0,1,0,1,0,1,0]]),
        ("max_accum", 0, 1, [[1]*8 for _ in range(4)], [[1]*8 for _ in range(4)], [[1]*8 for _ in range(4)]),
        ("multi_head_2", 1, 2,
            [[1,1,0,1,0,1,0,1], [0,1,1,0,1,0,1,0], [1,0,1,0,1,0,1,0], [1,1,1,1,0,0,0,0]],
            [[1,0,1,1,0,1,0,0], [0,1,1,0,1,1,0,1], [1,1,0,0,1,0,1,0], [0,0,1,1,1,1,0,1]],
            [[1,0,1,0,0,1,1,0], [0,1,0,1,1,0,0,1], [1,1,1,0,0,0,1,1], [0,0,1,1,1,1,0,0]]),
    ]
    attn_lines = []
    attn_records = []
    for name, causal, heads, q, k, v in attn_cases:
        out = binary_spike_attention(q, k, v, causal=bool(causal), num_heads=heads)
        q_hex = " ".join(f"{sum((b & 1) << idx for idx, b in enumerate(row)):02X}" for row in q)
        k_hex = " ".join(f"{sum((b & 1) << idx for idx, b in enumerate(row)):02X}" for row in k)
        v_hex = " ".join(f"{sum((b & 1) << idx for idx, b in enumerate(row)):02X}" for row in v)
        o_hex = " ".join(to_hex_signed(val, 16) for row in out for val in row)
        attn_lines.append(f"{causal} {heads} {q_hex} {k_hex} {v_hex} {o_hex}")
        attn_records.append({"case": name, "causal": causal, "heads": heads, "output_q4_12": out})
    (ds_dir / "attention_golden_vectors.txt").write_text("\n".join(attn_lines) + "\n", encoding="utf-8")
    intermediate["spiking_attention"] = attn_records

    # 3. Full Hierarchical Model inference across 4 consecutive steps of Scenario A + Scenario F
    model = HierarchicalHJEPAModel(weights, cfg)
    model_steps = []
    for step_idx in range(4):
        st = sc_meta["steps"][step_idx]
        res = model.step_observe_and_predict(
            image_u8=sc_imgs[step_idx],
            proprio_q4_12=st["proprio_q4_12"],
            action_q4_12=st["action_q4_12"],
            t_steps=T,
            horizon=2,
            readout_mode=0,
        )
        model_steps.append(res)
    intermediate["scenario_A_4steps"] = model_steps

    # Export raw image bytes (step 0) as hex for tb_visual_encoder & tb_hierarchical_model
    img0_flat = sc_imgs[0].flatten()
    (ds_dir / "visual_step0_img.mem").write_text(
        "\n".join(f"{int(px):02X}" for px in img0_flat) + "\n", encoding="utf-8"
    )
    (ds_dir / "visual_step0_expected.txt").write_text(
        " ".join(to_hex_signed(v, 16) for v in model_steps[0]["visual_global_readout"]) + "\n"
        + " ".join(to_hex_signed(v, 16) for v in model_steps[0]["visual_latent"]) + "\n",
        encoding="utf-8",
    )

    # Export action + macro-action golden vectors
    act_tests = [
        ("zero_act",    [0, 0, 0]),
        ("pos_fwd",     [2048, 0, 0]),
        ("neg_rev",     [-2048, 0, 0]),
        ("lateral",     [0, 1229, 0]),
        ("diagonal",    [1229, 1229, 819]),
    ]
    act_lines = []
    macro_seq = []
    for name, a_vec in act_tests:
        r = model.prim_act_enc.forward(a_vec, t_steps=T, readout_mode=0, clear_before=True)
        act_lines.append(
            " ".join(to_hex_signed(v, 16) for v in a_vec) + " " +
            " ".join(to_hex_signed(v, 16) for v in r["output_q4_12"])
        )
        macro_seq.append(r["output_q4_12"])
    (ds_dir / "prim_action_golden.txt").write_text("\n".join(act_lines) + "\n", encoding="utf-8")

    macro_res = model.macro_act_enc.forward(macro_seq[:2], t_steps_per_tok=T, readout_mode=0, clear_before=True)
    (ds_dir / "macro_action_golden.txt").write_text(
        " ".join(to_hex_signed(v, 16) for v in macro_seq[0]) + "\n" +
        " ".join(to_hex_signed(v, 16) for v in macro_seq[1]) + "\n" +
        " ".join(to_hex_signed(v, 16) for v in macro_res["output_q4_12"]) + "\n",
        encoding="utf-8",
    )

    # Export Hierarchical State Encoder golden vectors
    hse_in = model_steps[0]["fused_latent_l1"]
    hse_res = model.l2_state_enc.forward(hse_in, t_steps=T, readout_mode=0, clear_before=True)
    (ds_dir / "hse_golden.txt").write_text(
        " ".join(to_hex_signed(v, 16) for v in hse_in) + "\n" +
        " ".join(to_hex_signed(v, 16) for v in hse_res["output_q4_12"]) + "\n",
        encoding="utf-8",
    )

    # Export Predictor single-step & 3-step autoregressive rollout golden vectors
    z_hist = [model_steps[0]["fused_latent_l1"], model_steps[1]["fused_latent_l1"]]
    a_hist = [model_steps[0]["prim_action_latent_l1"], model_steps[1]["prim_action_latent_l1"]]
    fut_a  = [macro_seq[0], macro_seq[1], macro_seq[3]]  # zero, pos_fwd, lateral action transition!
    pred_roll = model.pred_l1.rollout(z_hist, a_hist, fut_a, t_steps=T, readout_mode=0, action_mod_enable=True)
    pred_lines = [
        " ".join(to_hex_signed(v, 16) for v in z_hist[0]),
        " ".join(to_hex_signed(v, 16) for v in z_hist[1]),
        " ".join(to_hex_signed(v, 16) for v in a_hist[0]),
        " ".join(to_hex_signed(v, 16) for v in a_hist[1]),
        " ".join(to_hex_signed(v, 16) for v in fut_a[0]),
        " ".join(to_hex_signed(v, 16) for v in fut_a[1]),
        " ".join(to_hex_signed(v, 16) for v in fut_a[2]),
        " ".join(to_hex_signed(v, 16) for v in pred_roll[0]["predicted_latent_q4_12"]),
        " ".join(to_hex_signed(v, 16) for v in pred_roll[1]["predicted_latent_q4_12"]),
        " ".join(to_hex_signed(v, 16) for v in pred_roll[2]["predicted_latent_q4_12"]),
    ]
    (ds_dir / "predictor_golden.txt").write_text("\n".join(pred_lines) + "\n", encoding="utf-8")
    intermediate["predictor_rollout_3step"] = [r["predicted_latent_q4_12"] for r in pred_roll]

    # Export 2-tick Full Hierarchical Model golden test vectors (tick 0 and tick 1, so L2 updates on tick 0 & tick 2 -> let's do 3 ticks!)
    # Save images 0, 1, 2 for tb_hierarchical_model
    for idx in range(3):
        (ds_dir / f"model_img_step{idx}.mem").write_text(
            "\n".join(f"{int(px):02X}" for px in sc_imgs[idx].flatten()) + "\n", encoding="utf-8"
        )
    hm_lines = []
    for idx in range(3):
        st = sc_meta["steps"][idx]
        ms = model_steps[idx]
        l2_p = ms["l2_rollout"][0] if ms["l2_updated"] else [0] * 8
        hm_lines.append(
            f"{idx} {int(ms['l2_updated'])} "
            + " ".join(to_hex_signed(v, 16) for v in st["proprio_q4_12"]) + " "
            + " ".join(to_hex_signed(v, 16) for v in st["action_q4_12"]) + " "
            + " ".join(to_hex_signed(v, 16) for v in ms["fused_latent_l1"]) + " "
            + " ".join(to_hex_signed(v, 16) for v in ms["l1_rollout"][0]) + " "
            + " ".join(to_hex_signed(v, 16) for v in ms["l1_rollout"][1]) + " "
            + " ".join(to_hex_signed(v, 16) for v in l2_p)
        )
    (ds_dir / "hierarchical_model_golden.txt").write_text("\n".join(hm_lines) + "\n", encoding="utf-8")
    return intermediate


def main() -> None:
    weights, cfg = load_weights_and_cfg()
    data_dir = ROOT / "datasets" / "mock_robot_data"
    index = json.loads((data_dir / "dataset_index.json").read_text(encoding="utf-8"))

    all_scenarios = {}
    sc_a_meta, sc_a_imgs = None, None
    for sc in index["scenarios"]:
        meta = json.loads((ROOT / sc["metadata_path"]).read_text(encoding="utf-8"))
        imgs = np.load(ROOT / sc["images_path"])
        if sc["name"] == "scenario_A_straight":
            sc_a_meta, sc_a_imgs = meta, imgs

        model = HierarchicalHJEPAModel(weights, cfg)
        traj_out = []
        for k in range(4):  # 4 steps per scenario for concise, deterministic golden archive
            st = meta["steps"][k]
            res = model.step_observe_and_predict(
                image_u8=imgs[k],
                proprio_q4_12=st["proprio_q4_12"],
                action_q4_12=st["action_q4_12"],
                t_steps=cfg["T_STEPS"],
                horizon=2,
                readout_mode=0,
            )
            traj_out.append(res)
        all_scenarios[sc["name"]] = traj_out

    assert sc_a_meta is not None and sc_a_imgs is not None
    intermediate = export_module_vectors(weights, cfg, sc_a_meta, sc_a_imgs)

    expected = {
        "disclaimer": (
            "Golden reference outputs generated from SEED=42 deterministic mock weights and "
            "synthetic Mecanum trajectories. Used for bit-exact RTL verification only."
        ),
        "config": cfg,
        "intermediate_module_outputs": intermediate,
        "scenario_outputs": all_scenarios,
    }
    out_path = ROOT / "datasets" / "expected_outputs.json"
    out_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"[inference] Wrote golden reference outputs to {out_path} ({len(all_scenarios)} scenarios).")


if __name__ == "__main__":
    main()
