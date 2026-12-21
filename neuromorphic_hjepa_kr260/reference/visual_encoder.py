"""
Compact SpikingResformer-Inspired Visual Encoder (Section 7).
Exact bit-for-bit match with rtl/encoder/spiking_patch_embedding.sv and
rtl/encoder/spiking_visual_encoder.sv.

Pipeline (Config A: 32x32x3 -> 64 patches of 4x4, C=16 -> latent dim 8):
  1. Deterministic Rate Coding of normalized 8-bit RGB pixels over T steps.
  2. Patch Embedding (4x4x3=48 -> 16) + precomputed Q4.12 Positional Encoding + LIF.
  3. Spiking Visual Block (configurable count):
     - Binary Q, K, V LIF projections (16 -> 16)
     - Non-causal Binary Spike Attention (64 tokens, D=16)
     - Spike-driven Current-Domain Residual Connection + LIF
     - Two-layer LIF MLP (16 -> 16 -> 16) + Current-Domain Residual + LIF
  4. Global Spatial-Temporal Spike Readout: r_c = (sum_{t,n} s_{n,c}[t] << 12) // (T * N)
  5. Visual Projection (2-layer LIF MLP: 16 -> 16 -> 8) -> visual_latent (Q4.12).
"""

from __future__ import annotations
import numpy as np
from .fixed_point import (
    pixel_to_x_int,
    rate_encode_step,
    q4_12_to_q8_16,
    sat_add_q8_16,
    sat_q4_12,
    bias_q4_12_to_acc,
    acc_to_q8_16,
    sat_acc,
)
from .lif_neuron import LIFNeuron
from .spiking_mlp import SpikingLinearLayer, SpikingMLP, dense_current_spikes
from .spiking_attention import binary_spike_attention
from .spiking_residual import SpikingResidualBlock


class SpikingVisualEncoder:
    def __init__(self, weights: dict[str, np.ndarray], cfg: dict):
        self.img_h = cfg["IMG_H"]
        self.img_w = cfg["IMG_W"]
        self.img_c = cfg["IMG_C"]
        self.patch_p = cfg["PATCH_P"]
        self.n_patches_h = self.img_h // self.patch_p
        self.n_patches_w = self.img_w // self.patch_p
        self.n_patches = self.n_patches_h * self.n_patches_w
        self.vis_ch = cfg["VIS_CH"]
        self.leak = cfg["DEFAULT_LEAK_UQ0_16"]
        self.vth = cfg["DEFAULT_VTH_Q8_16"]

        self.patch_w = np.asarray(weights["vis_patch_w"], dtype=np.int32)   # [16, 48]
        self.patch_b = np.asarray(weights["vis_patch_b"], dtype=np.int32)   # [16]
        self.pos_enc = np.asarray(weights["vis_pos_enc"], dtype=np.int32)   # [64, 16]

        self.wq = np.asarray(weights["vis_attn_wq"], dtype=np.int32)
        self.bq = np.asarray(weights["vis_attn_bq"], dtype=np.int32)
        self.wk = np.asarray(weights["vis_attn_wk"], dtype=np.int32)
        self.bk = np.asarray(weights["vis_attn_bk"], dtype=np.int32)
        self.wv = np.asarray(weights["vis_attn_wv"], dtype=np.int32)
        self.bv = np.asarray(weights["vis_attn_bv"], dtype=np.int32)

        self.mlp_w1 = np.asarray(weights["vis_mlp_w1"], dtype=np.int32)
        self.mlp_b1 = np.asarray(weights["vis_mlp_b1"], dtype=np.int32)
        self.mlp_w2 = np.asarray(weights["vis_mlp_w2"], dtype=np.int32)
        self.mlp_b2 = np.asarray(weights["vis_mlp_b2"], dtype=np.int32)

        self.projector = SpikingMLP(
            weights["vis_proj_w1"],
            weights["vis_proj_b1"],
            weights["vis_proj_w2"],
            weights["vis_proj_b2"],
            leak=self.leak,
            vth=self.vth,
        )

    def _extract_patch_xint(self, image_u8: np.ndarray, t_steps: int) -> list[list[int]]:
        patches = []
        p = self.patch_p
        for pr in range(self.n_patches_h):
            for pc in range(self.n_patches_w):
                vec = []
                for dr in range(p):
                    for dc in range(p):
                        for ch in range(self.img_c):
                            vec.append(pixel_to_x_int(int(image_u8[pr * p + dr, pc * p + dc, ch]), t_steps))
                patches.append(vec)
        return patches

    def forward(
        self,
        image_u8: np.ndarray,
        t_steps: int = 4,
        phase: int = 0,
        readout_mode: int = 0,
    ) -> dict:
        patches_xint = self._extract_patch_xint(image_u8, t_steps)
        n_tok = self.n_patches
        ch = self.vis_ch

        # Persistent membrane states per spatial token across t = 0..T-1
        patch_neurons = [[LIFNeuron(self.leak, self.vth) for _ in range(ch)] for _ in range(n_tok)]
        q_neurons     = [[LIFNeuron(self.leak, self.vth) for _ in range(ch)] for _ in range(n_tok)]
        k_neurons     = [[LIFNeuron(self.leak, self.vth) for _ in range(ch)] for _ in range(n_tok)]
        v_neurons     = [[LIFNeuron(self.leak, self.vth) for _ in range(ch)] for _ in range(n_tok)]
        res1_blocks   = [SpikingResidualBlock(ch, self.leak, self.vth) for _ in range(n_tok)]
        mlp1_neurons  = [[LIFNeuron(self.leak, self.vth) for _ in range(ch)] for _ in range(n_tok)]
        mlp2_neurons  = [[LIFNeuron(self.leak, self.vth) for _ in range(ch)] for _ in range(n_tok)]
        res2_blocks   = [SpikingResidualBlock(ch, self.leak, self.vth) for _ in range(n_tok)]

        global_spike_counts = [0] * ch
        any_ovf = False

        for t in range(t_steps):
            # 1. Rate-coded Patch Embedding + Positional Encoding + LIF
            z_tok = []
            z_curr_skip = []
            for n in range(n_tok):
                spk_in = [rate_encode_step(xi, t, phase, t_steps) for xi in patches_xint[n]]
                currs, ovf_c = dense_current_spikes(spk_in, self.patch_w, self.patch_b)
                any_ovf = any_ovf or ovf_c
                tok_spk = []
                tok_cur = []
                for c in range(ch):
                    c_pos, ovf_p = sat_add_q8_16(currs[c], q4_12_to_q8_16(int(self.pos_enc[n, c])))
                    res = patch_neurons[n][c].step(c_pos)
                    tok_spk.append(res.spike_out)
                    tok_cur.append(c_pos)
                    any_ovf = any_ovf or ovf_p or bool(res.overflow_flag)
                z_tok.append(tok_spk)
                z_curr_skip.append(tok_cur)

            # 2. Spiking Q, K, V projections
            q_mat, k_mat, v_mat = [], [], []
            for n in range(n_tok):
                cq, oq = dense_current_spikes(z_tok[n], self.wq, self.bq)
                ck, ok = dense_current_spikes(z_tok[n], self.wk, self.bk)
                cv, ov = dense_current_spikes(z_tok[n], self.wv, self.bv)
                any_ovf = any_ovf or oq or ok or ov
                qs, ks, vs = [], [], []
                for c in range(ch):
                    rq = q_neurons[n][c].step(cq[c])
                    rk = k_neurons[n][c].step(ck[c])
                    rv = v_neurons[n][c].step(cv[c])
                    qs.append(rq.spike_out)
                    ks.append(rk.spike_out)
                    vs.append(rv.spike_out)
                    any_ovf = any_ovf or bool(rq.overflow_flag) or bool(rk.overflow_flag) or bool(rv.overflow_flag)
                q_mat.append(qs)
                k_mat.append(ks)
                v_mat.append(vs)

            # 3. Non-causal Binary Spike Attention (output in Q4.12)
            attn_out = binary_spike_attention(q_mat, k_mat, v_mat, causal=False, num_heads=1)

            # 4. Current-domain residual 1 + LIF, then 2-layer LIF MLP + residual 2
            for n in range(n_tok):
                i_attn = [q4_12_to_q8_16(v) for v in attn_out[n]]
                r1_spk, _, or1 = res1_blocks[n].step(i_attn, z_curr_skip[n])
                any_ovf = any_ovf or or1

                # FFN Layer 1
                cm1, om1 = dense_current_spikes(r1_spk, self.mlp_w1, self.mlp_b1)
                h_spk = []
                for c in range(ch):
                    rm1 = mlp1_neurons[n][c].step(cm1[c])
                    h_spk.append(rm1.spike_out)
                    any_ovf = any_ovf or om1 or bool(rm1.overflow_flag)

                # FFN Layer 2 current + skip from attention residual current
                cm2, om2 = dense_current_spikes(h_spk, self.mlp_w2, self.mlp_b2)
                r2_spk, _, or2 = res2_blocks[n].step(cm2, i_attn)
                any_ovf = any_ovf or om2 or or2

                for c in range(ch):
                    global_spike_counts[c] += r2_spk[c]

        # 5. Global Readout: r_c = (count << 12) // (T * N) in Q4.12
        denom = max(1, t_steps * n_tok)
        global_r = []
        for c in range(ch):
            v, o = sat_q4_12((global_spike_counts[c] << 12) // denom)
            global_r.append(v)
            any_ovf = any_ovf or o

        # 6. Visual Projector (2-layer LIF MLP: 16 -> 16 -> 8)
        proj_res = self.projector.forward(global_r, t_steps=t_steps, in_is_spike=False, readout_mode=readout_mode, clear_before=True)
        return {
            "visual_latent_q4_12": proj_res["output_q4_12"],
            "global_readout_q4_12": global_r,
            "global_spike_counts": global_spike_counts,
            "proj_spike_counts": proj_res["spike_counts"],
            "overflow": int(any_ovf or bool(proj_res["overflow"])),
        }
