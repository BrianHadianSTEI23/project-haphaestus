"""
Hierarchical Causal Spiking Transformer Predictor (Section 13).
Exact bit-for-bit match with rtl/predictor/spiking_predictor.sv.

Pipeline per simulation step t = 0..T-1 across context tokens i = 0..N-1:
  1. Input projection:       I_in[i] = z[i] W_in + b_in  -> X0[i] = LIF(I_in[i] + P[i])
  2. Spiking Q/K/V proj:     Q[i], K[i], V[i] = LIF(X0[i] W_{Q,K,V} + b_{Q,K,V})
  3. Causal Spike Attention: A_bar = BinaryAttn(Q, K, V, causal=True, heads=H)
  4. Spike Residual:         I_res[i] = q4_12_to_q8_16(A_bar[i]) + (I_in[i] + P[i])
  5. Action Modulation:      g(a[i]) = a[i] W_g + b_g; I_mod[i] = I_res[i] + g(a[i]) (if enabled)
                             X_mod[i] = LIF(I_mod[i])
  6. LIF Feed-Forward Net:   H[i] = LIF(X_mod[i] W1 + b1); Y[i] = LIF(H[i] W2 + b2)
  7. Output projection:      O_spk[i] = LIF(Y[i] W_out + b_out)
  8. Latent Readout (last token i = N-1): z_hat_{t+1} = D(O_spk[N-1][0..T-1])

NOTE: Action-conditioned current modulation is a proposed neuromorphic replacement
      for continuous AdaLN, not mathematically identical to AdaLN.
"""

from __future__ import annotations
import numpy as np
from .fixed_point import q4_12_to_q8_16, sat_add_q8_16
from .lif_neuron import LIFNeuron
from .spiking_mlp import dense_current_continuous, dense_current_spikes, decode_readout
from .spiking_attention import binary_spike_attention


class SpikingPredictor:
    def __init__(
        self,
        weights: dict[str, np.ndarray],
        prefix: str = "pred_l1",
        num_heads: int = 1,
        leak: int = 57344,
        vth: int = 32768,
    ):
        self.prefix = prefix
        self.num_heads = num_heads
        self.leak = leak
        self.vth = vth

        self.win   = np.asarray(weights[f"{prefix}_win"], dtype=np.int32)
        self.bin   = np.asarray(weights[f"{prefix}_bin"], dtype=np.int32)
        self.pos   = np.asarray(weights[f"{prefix}_pos"], dtype=np.int32)
        self.wq    = np.asarray(weights[f"{prefix}_wq"], dtype=np.int32)
        self.bq    = np.asarray(weights[f"{prefix}_bq"], dtype=np.int32)
        self.wk    = np.asarray(weights[f"{prefix}_wk"], dtype=np.int32)
        self.bk    = np.asarray(weights[f"{prefix}_bk"], dtype=np.int32)
        self.wv    = np.asarray(weights[f"{prefix}_wv"], dtype=np.int32)
        self.bv    = np.asarray(weights[f"{prefix}_bv"], dtype=np.int32)
        self.wg    = np.asarray(weights[f"{prefix}_wg"], dtype=np.int32)
        self.bg    = np.asarray(weights[f"{prefix}_bg"], dtype=np.int32)
        self.ff_w1 = np.asarray(weights[f"{prefix}_ff_w1"], dtype=np.int32)
        self.ff_b1 = np.asarray(weights[f"{prefix}_ff_b1"], dtype=np.int32)
        self.ff_w2 = np.asarray(weights[f"{prefix}_ff_w2"], dtype=np.int32)
        self.ff_b2 = np.asarray(weights[f"{prefix}_ff_b2"], dtype=np.int32)
        self.wout  = np.asarray(weights[f"{prefix}_wout"], dtype=np.int32)
        self.bout  = np.asarray(weights[f"{prefix}_bout"], dtype=np.int32)

        self.d_model = self.win.shape[0]
        self.d_ff = self.ff_w1.shape[0]
        self.out_dim = self.wout.shape[0]
        self.max_ctx = self.pos.shape[0]

    def predict_next(
        self,
        z_ctx: list[list[int]],
        a_ctx: list[list[int]],
        t_steps: int = 4,
        readout_mode: int = 0,
        action_mod_enable: bool = True,
    ) -> dict:
        n_tok = len(z_ctx)
        assert 1 <= n_tok <= self.max_ctx
        assert len(a_ctx) == n_tok

        dm = self.d_model
        dff = self.d_ff
        od = self.out_dim

        # Per-token persistent LIF states across t = 0..T-1
        in_lif   = [[LIFNeuron(self.leak, self.vth) for _ in range(dm)]  for _ in range(n_tok)]
        q_lif    = [[LIFNeuron(self.leak, self.vth) for _ in range(dm)]  for _ in range(n_tok)]
        k_lif    = [[LIFNeuron(self.leak, self.vth) for _ in range(dm)]  for _ in range(n_tok)]
        v_lif    = [[LIFNeuron(self.leak, self.vth) for _ in range(dm)]  for _ in range(n_tok)]
        mod_lif  = [[LIFNeuron(self.leak, self.vth) for _ in range(dm)]  for _ in range(n_tok)]
        ff1_lif  = [[LIFNeuron(self.leak, self.vth) for _ in range(dff)] for _ in range(n_tok)]
        ff2_lif  = [[LIFNeuron(self.leak, self.vth) for _ in range(dm)]  for _ in range(n_tok)]
        out_lif  = [LIFNeuron(self.leak, self.vth) for _ in range(od)]

        # Precompute time-invariant input currents & action modulation currents for context tokens
        any_ovf = False
        in_currs_pos = []
        act_currs = []
        for i in range(n_tok):
            ci, oi = dense_current_continuous(z_ctx[i], self.win, self.bin)
            any_ovf = any_ovf or oi
            ci_pos = []
            for d in range(dm):
                cp, op = sat_add_q8_16(ci[d], q4_12_to_q8_16(int(self.pos[i, d])))
                any_ovf = any_ovf or op
                ci_pos.append(cp)
            in_currs_pos.append(ci_pos)

            if action_mod_enable:
                ga, og = dense_current_continuous(a_ctx[i], self.wg, self.bg)
                any_ovf = any_ovf or og
                act_currs.append(ga)
            else:
                act_currs.append([0] * dm)

        out_counts = [0] * od
        out_mems = [0] * od

        for _ in range(t_steps):
            # 1-2. Input LIF + Q/K/V LIF projections
            q_mat, k_mat, v_mat = [], [], []
            for i in range(n_tok):
                x0 = []
                for d in range(dm):
                    r = in_lif[i][d].step(in_currs_pos[i][d])
                    x0.append(r.spike_out)
                    any_ovf = any_ovf or bool(r.overflow_flag)

                cq, oq = dense_current_spikes(x0, self.wq, self.bq)
                ck, ok = dense_current_spikes(x0, self.wk, self.bk)
                cv, ov = dense_current_spikes(x0, self.wv, self.bv)
                any_ovf = any_ovf or oq or ok or ov

                qs, ks, vs = [], [], []
                for d in range(dm):
                    rq = q_lif[i][d].step(cq[d])
                    rk = k_lif[i][d].step(ck[d])
                    rv = v_lif[i][d].step(cv[d])
                    qs.append(rq.spike_out)
                    ks.append(rk.spike_out)
                    vs.append(rv.spike_out)
                    any_ovf = any_ovf or bool(rq.overflow_flag) or bool(rk.overflow_flag) or bool(rv.overflow_flag)
                q_mat.append(qs)
                k_mat.append(ks)
                v_mat.append(vs)

            # 3. Causal Binary Spike Attention
            attn_out = binary_spike_attention(q_mat, k_mat, v_mat, causal=True, num_heads=self.num_heads)

            # 4-6. Residual + Action Current Modulation + FFN (for last token or all tokens;
            #      for single-block predictor, only token N-1 feeds the next-step readout,
            #      and causal attention already aggregated 0..N-1 into token N-1!)
            last = n_tok - 1
            x_mod = []
            for d in range(dm):
                i_res, o1 = sat_add_q8_16(q4_12_to_q8_16(attn_out[last][d]), in_currs_pos[last][d])
                i_mod, o2 = sat_add_q8_16(i_res, act_currs[last][d])
                rm = mod_lif[last][d].step(i_mod)
                x_mod.append(rm.spike_out)
                any_ovf = any_ovf or o1 or o2 or bool(rm.overflow_flag)

            c_ff1, of1 = dense_current_spikes(x_mod, self.ff_w1, self.ff_b1)
            any_ovf = any_ovf or of1
            h_ff = []
            for d in range(dff):
                rf1 = ff1_lif[last][d].step(c_ff1[d])
                h_ff.append(rf1.spike_out)
                any_ovf = any_ovf or bool(rf1.overflow_flag)

            c_ff2, of2 = dense_current_spikes(h_ff, self.ff_w2, self.ff_b2)
            any_ovf = any_ovf or of2
            y_ff = []
            for d in range(dm):
                rf2 = ff2_lif[last][d].step(c_ff2[d])
                y_ff.append(rf2.spike_out)
                any_ovf = any_ovf or bool(rf2.overflow_flag)

            # 7. Output projection + LIF
            c_out, oo = dense_current_spikes(y_ff, self.wout, self.bout)
            any_ovf = any_ovf or oo
            for d in range(od):
                ro = out_lif[d].step(c_out[d])
                out_counts[d] += ro.spike_out
                out_mems[d] = ro.membrane_out
                any_ovf = any_ovf or bool(ro.overflow_flag)

        pred_latent, ovf_d = decode_readout(out_counts, out_mems, t_steps, readout_mode)
        return {
            "predicted_latent_q4_12": pred_latent,
            "spike_counts": out_counts,
            "membranes": out_mems,
            "overflow": int(any_ovf or ovf_d),
        }

    def rollout(
        self,
        z_history: list[list[int]],
        a_history: list[list[int]],
        future_actions: list[list[int]],
        t_steps: int = 4,
        readout_mode: int = 0,
        action_mod_enable: bool = True,
    ) -> list[dict]:
        """
        Autoregressive rollout WITHOUT mutating the caller's observed z_history/a_history.
        """
        work_z = [list(z) for z in z_history[-self.max_ctx:]]
        work_a = [list(a) for a in a_history[-self.max_ctx:]]
        results = []

        for step_idx, next_act in enumerate(future_actions):
            res = self.predict_next(
                work_z,
                work_a,
                t_steps=t_steps,
                readout_mode=readout_mode,
                action_mod_enable=action_mod_enable,
            )
            res["rollout_step"] = step_idx + 1
            results.append(res)

            # Shift working context window
            work_z.append(list(res["predicted_latent_q4_12"]))
            work_a.append(list(next_act))
            if len(work_z) > self.max_ctx:
                work_z = work_z[-self.max_ctx:]
                work_a = work_a[-self.max_ctx:]

        return results
