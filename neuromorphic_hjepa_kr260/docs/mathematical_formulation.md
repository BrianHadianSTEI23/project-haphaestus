# Mathematical Formulation

Every equation below is implemented identically in synthesizable SystemVerilog (`rtl/`) and the independent Python golden reference (`reference/`).

## 1. Leaky Integrate-and-Fire (LIF) Neuron

For neuron $j$ at simulation step $t \in \{0, \dots, T-1\}$:

$$I_j[t] = \sum_i w_{ij} x_i[t] + b_j$$

$$u_j^{\text{pre}}[t+1] = \text{sat}_{Q8.16}\Big(\text{round}_{Q8.16}(\beta_j u_j[t]) + I_j[t]\Big)$$

$$s_j[t+1] = \begin{cases} 1 & u_j^{\text{pre}}[t+1] \ge V_{\text{th},j} \\ 0 & \text{otherwise} \end{cases}$$

$$u_j[t+1] = \begin{cases} \text{sat}_{Q8.16}(u_j^{\text{pre}}[t+1] - V_{\text{th},j}) & s_j[t+1] = 1 \\ u_j^{\text{pre}}[t+1] & s_j[t+1] = 0 \end{cases}$$

## 2. Adaptive LIF (ALIF) Neuron (Macro-Action Aggregator)

Explicit update ordering (eliminating ambiguity over current vs. previous spike):
1. $u_{\text{dec}} = \text{round}_{Q8.16}(\beta_u u_j[t])$
2. $u_j^{\text{pre}}[t+1] = \text{sat}_{Q8.16}(u_{\text{dec}} + I_j[t])$
3. $b_j[t+1] = \text{sat}_{[0, U_{\max}]}\big(\text{round}_{Q8.16}(\beta_b b_j[t]) + s_j[t]\big)$ using previous spike $s_j[t]$
4. $V_{\text{th},j}[t+1] = \text{sat}_{Q8.16}\big(V_0 + \text{round}_{Q8.16}(\rho \, b_j[t+1])\big)$
5. $s_j[t+1] = \mathbb{I}(u_j^{\text{pre}}[t+1] \ge V_{\text{th},j}[t+1])$
6. $u_j[t+1] = u_j^{\text{pre}}[t+1] - s_j[t+1] V_{\text{th},j}[t+1]$ (saturated)

## 3. Input Encoding Modes

- **Mode 0 — Signed Current Encoding** (Proprioception & Actions): $I_{\text{in}} = x \cdot 2^4$ (exact Q4.12 $\to$ Q8.16).
- **Mode 1 — Deterministic Rate Coding** (RGB Images):
  $$x_{\text{int}} = \text{clamp}\left(\left\lfloor \frac{x_{u8} \cdot T + 128}{256} \right\rfloor, 0, T\right), \quad s[t] = \mathbb{I}\big(((t \cdot x_{\text{int}} + p) \bmod T) < x_{\text{int}}\big)$$
  *Information loss*: Quantizing an 8-bit intensity into $T$ discrete steps yields at most $T+1$ distinct spike counts (resolution $1/T$; e.g., 25% step granularity at $T=4$, 12.5% at $T=8$). The `input_encoder.sv` interface is modular so latency/temporal/delta encodings can drop in directly.

## 4. Visual Encoder

- **Patch Embedding & Positional Encoding**:
  $$I'_{p,q,c}[t] = \text{sat}_{Q8.16}\left(\sum_{r,k,d} W_{r,k,d,c} s_{pP+r,qP+k,d}[t] + b_c + P_{p,q,c}\right), \quad Z_{p,q,c}[t] = \text{LIF}(I'_{p,q,c}[t])$$
- **Custom Binary Spike-Driven QK Attention**:
  $$A_{ij}^{(h)}[t] = \begin{cases} 0 & \text{if causal and } j > i \\ \sum_{d=0}^{D_k-1} (Q_{i,d}^{(h)}[t] \land K_{j,d}^{(h)}[t]) & \text{otherwise} \end{cases}$$
  $$O_{i,d}^{(h)}[t] = \sum_{j=0}^{N-1} A_{ij}^{(h)}[t] \, V_{j,d}^{(h)}[t], \qquad \bar{O}_{i,d}^{(h)}[t] = \left\lfloor \frac{O_{i,d}^{(h)}[t] \cdot 2^{12}}{\max(1, \sum_j A_{ij}^{(h)}[t])} \right\rfloor \in [0, 4096]_{Q4.12}$$
- **Current-Domain Residual**: $I_{\text{res}}[t] = \text{sat}_{Q8.16}(I_{\text{main}}[t] + I_{\text{skip}}[t])$, $Y[t] = \text{LIF}(I_{\text{res}}[t])$.
- **Global Spatial-Temporal Readout**: $r_c = \lfloor (\sum_{t=0}^{T-1}\sum_{n=0}^{N-1} s_{n,c}[t] \cdot 2^{12}) / (T \cdot N) \rfloor$.

## 5. Causal Spiking Predictor & Autoregressive Rollout

For hierarchy level $l \in \{1, 2\}$ with context length $N \le 4$:
- Input & positional current: $I_{\text{in},i} = z_i W_{\text{in}} + b_{\text{in}} + P_i$, $X_{0,i}[t] = \text{LIF}(I_{\text{in},i})$
- Binary projections: $Q_i[t], K_i[t], V_i[t] = \text{LIF}(X_{0,i}[t] W_{Q,K,V} + b_{Q,K,V})$
- Causal binary attention $\bar{O}[t]$ with hardware mask $j \le i$
- Action-conditioned current modulation: $g(a_i) = a_i W_g + b_g$, $I_{\text{mod}}[t] = \text{sat}(\bar{O}_{N-1}[t] + I_{\text{in},N-1} + g(a_{N-1}))$, $X_{\text{mod}}[t] = \text{LIF}(I_{\text{mod}}[t])$
- Two-layer LIF FFN ($D \to D_{ff} \to D$) + Output LIF projection ($D \to D_{\text{lat}}$)
- **Latent Readout Modes**:
  - Mode 0 (Rate): $\hat{z}_j = \lfloor (\sum_t s_j[t] \cdot 2^{12}) / T \rfloor$
  - Mode 1 (Membrane): $\hat{z}_j = \text{sat}_{Q4.12}((u_j[T] + 8) \gg 4)$
- **Autoregressive Rollout**: $\hat{z}_{t+k} = F_\theta^{(l)}([z_{\le t}, \hat{z}_{t+1:t+k-1}], a_{\le t+k-1})$ executed on a separate working context buffer inside `temporal_memory.sv` without mutating observed history.
