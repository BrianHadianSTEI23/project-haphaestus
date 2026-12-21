"""
Full Two-Level (Configurable N-Level) Neuromorphic H-JEPA Hierarchical Model.
Coordinates:
  - Visual Encoder + Proprioceptive Encoder -> Latent Fusion -> z^(1)
  - Primitive Action Encoder -> z_a^(1)
  - Level 1 Causal Predictor (stride 1) + Autoregressive Rollout
  - Level 2 Hierarchical State Encoder (stride 2) -> z^(2)
  - Level 2 Recurrent ALIF Macro-Action Encoder (window K=2) -> z_a^(2)
  - Level 2 Causal Predictor (stride 2) + Autoregressive Rollout
  - Persistent Temporal Memory (never overwrites observed history during rollout)
"""

from __future__ import annotations
import numpy as np
from .visual_encoder import SpikingVisualEncoder
from .proprio_encoder import ProprioEncoder, LatentFusion
from .action_encoder import PrimitiveActionEncoder, MacroActionEncoder
from .hierarchical_encoder import HierarchicalStateEncoder
from .spiking_predictor import SpikingPredictor


class HierarchicalHJEPAModel:
    def __init__(self, weights: dict[str, np.ndarray], cfg: dict):
        self.cfg = cfg
        leak = cfg["DEFAULT_LEAK_UQ0_16"]
        vth = cfg["DEFAULT_VTH_Q8_16"]

        self.visual_enc = SpikingVisualEncoder(weights, cfg)
        self.proprio_enc = ProprioEncoder(
            weights["proprio_w1"], weights["proprio_b1"],
            weights["proprio_w2"], weights["proprio_b2"],
            leak=leak, vth=vth,
        )
        self.fusion = LatentFusion(
            weights["fusion_w"], weights["fusion_b"],
            vis_dim=cfg["VIS_LATENT_DIM"],
            proprio_dim=cfg["PROPRIO_LATENT_DIM"],
            leak=leak, vth=vth,
        )
        self.prim_act_enc = PrimitiveActionEncoder(
            weights["prim_act_w1"], weights["prim_act_b1"],
            weights["prim_act_w2"], weights["prim_act_b2"],
            leak=leak, vth=vth,
        )
        self.macro_act_enc = MacroActionEncoder(
            weights["macro_act_win"], weights["macro_act_wrec"], weights["macro_act_b"],
            beta_u=cfg["ALIF_BETA_U_UQ0_16"],
            beta_b=cfg["ALIF_BETA_B_UQ0_16"],
            v_base=cfg["ALIF_V0_Q8_16"],
            rho=cfg["ALIF_RHO_Q4_12"],
        )
        self.l2_state_enc = HierarchicalStateEncoder(
            weights["l2_state_w1"], weights["l2_state_b1"],
            weights["l2_state_w2"], weights["l2_state_b2"],
            stride=cfg["STRIDES"][1],
            leak=leak, vth=vth,
        )
        self.pred_l1 = SpikingPredictor(weights, prefix="pred_l1", num_heads=cfg["PRED_HEADS"], leak=leak, vth=vth)
        self.pred_l2 = SpikingPredictor(weights, prefix="pred_l2", num_heads=cfg["PRED_HEADS"], leak=leak, vth=vth)

        self.reset_memory()

    def reset_memory(self) -> None:
        self.tick = 0
        self.l1_z_hist: list[list[int]] = []
        self.l1_a_hist: list[list[int]] = []
        self.l2_z_hist: list[list[int]] = []
        self.l2_a_hist: list[list[int]] = []
        self.macro_buf: list[list[int]] = []

    def step_observe_and_predict(
        self,
        image_u8: np.ndarray,
        proprio_q4_12: list[int],
        action_q4_12: list[int],
        t_steps: int = 4,
        horizon: int = 2,
        readout_mode: int = 0,
        enable_l1: bool = True,
        enable_l2: bool = True,
        future_actions_q4_12: list[list[int]] | None = None,
    ) -> dict:
        # 1. Sensory & Primitive Action Encoding
        vis_res = self.visual_enc.forward(image_u8, t_steps=t_steps, readout_mode=readout_mode)
        pro_res = self.proprio_enc.forward(proprio_q4_12, t_steps=t_steps, readout_mode=readout_mode)
        fus_res = self.fusion.forward(
            vis_res["visual_latent_q4_12"],
            pro_res["output_q4_12"],
            t_steps=t_steps,
            readout_mode=readout_mode,
        )
        act_res = self.prim_act_enc.forward(action_q4_12, t_steps=t_steps, readout_mode=readout_mode)

        z1 = fus_res["output_q4_12"]
        a1 = act_res["output_q4_12"]

        # Append to Level 1 persistent history (ring up to PRED_CTX_LEN)
        ctx_len = self.cfg["PRED_CTX_LEN"]
        self.l1_z_hist.append(list(z1))
        self.l1_a_hist.append(list(a1))
        if len(self.l1_z_hist) > ctx_len:
            self.l1_z_hist = self.l1_z_hist[-ctx_len:]
            self.l1_a_hist = self.l1_a_hist[-ctx_len:]

        # Encode future action sequence for rollout (default: repeat current action)
        if future_actions_q4_12 is None:
            fut_a1 = [list(a1) for _ in range(horizon)]
        else:
            fut_a1 = [
                self.prim_act_enc.forward(fa, t_steps=t_steps, readout_mode=readout_mode)["output_q4_12"]
                for fa in future_actions_q4_12[:horizon]
            ]

        # 2. Level 1 Autoregressive Prediction
        l1_rollout = []
        if enable_l1:
            l1_rollout = self.pred_l1.rollout(
                self.l1_z_hist,
                self.l1_a_hist,
                fut_a1,
                t_steps=t_steps,
                readout_mode=readout_mode,
            )

        # 3. Level 2 Hierarchical State & Macro-Action Encoding (stride = s_2)
        self.macro_buf.append(list(a1))
        k_win = self.cfg["MACRO_WINDOW_K"]
        if len(self.macro_buf) > k_win:
            self.macro_buf = self.macro_buf[-k_win:]

        l2_updated = False
        z2 = None
        a2 = None
        l2_rollout = []

        if enable_l2 and self.l2_state_enc.should_sample(self.tick):
            l2_updated = True
            z2_res = self.l2_state_enc.forward(z1, t_steps=t_steps, readout_mode=readout_mode)
            z2 = z2_res["output_q4_12"]

            # Pad macro window with earliest action if fewer than K actions seen yet
            seq = list(self.macro_buf)
            while len(seq) < k_win:
                seq.insert(0, list(seq[0]))
            a2_res = self.macro_act_enc.forward(seq, t_steps_per_tok=t_steps, readout_mode=readout_mode)
            a2 = a2_res["output_q4_12"]

            self.l2_z_hist.append(list(z2))
            self.l2_a_hist.append(list(a2))
            if len(self.l2_z_hist) > ctx_len:
                self.l2_z_hist = self.l2_z_hist[-ctx_len:]
                self.l2_a_hist = self.l2_a_hist[-ctx_len:]

            fut_a2 = [list(a2) for _ in range(horizon)]
            l2_rollout = self.pred_l2.rollout(
                self.l2_z_hist,
                self.l2_a_hist,
                fut_a2,
                t_steps=t_steps,
                readout_mode=readout_mode,
            )

        out = {
            "tick": self.tick,
            "visual_latent": vis_res["visual_latent_q4_12"],
            "visual_global_readout": vis_res["global_readout_q4_12"],
            "proprio_latent": pro_res["output_q4_12"],
            "fused_latent_l1": z1,
            "prim_action_latent_l1": a1,
            "l1_rollout": [r["predicted_latent_q4_12"] for r in l1_rollout],
            "l2_updated": l2_updated,
            "state_latent_l2": z2,
            "macro_action_latent_l2": a2,
            "l2_rollout": [r["predicted_latent_q4_12"] for r in l2_rollout],
            "overflow": int(
                vis_res["overflow"]
                or pro_res["overflow"]
                or fus_res["overflow"]
                or act_res["overflow"]
                or any(r["overflow"] for r in l1_rollout)
                or any(r["overflow"] for r in l2_rollout)
            ),
        }
        self.tick += 1
        return out
