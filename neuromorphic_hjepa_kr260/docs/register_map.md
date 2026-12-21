# AXI4-Lite Control Register Map & AXI4-Stream Packet Protocol

Base Address (KR260 PS-PL M_AXI_HPM0_FPD): `0xA000_0000` (4 KB aperture).

## 1. AXI4-Lite Register Map (`rtl/interface/axi_control.sv`)

| Offset | Register | Access | Reset Value | Bit Fields |
| :---: | :--- | :---: | :---: | :--- |
| `0x00` | `CTRL` | W | `0x0000_0000` | `[0]` Start Inference (self-clearing pulse; ignored if busy or no valid frame); `[1]` Clear Temporal Memory; `[2]` Clear Done Sticky |
| `0x04` | `STATUS` | R | `0x0000_0000` | `[0]` `core_busy`; `[1]` `done_sticky`; `[2]` `frame_error`; `[3]` `overflow_flag`; `[4]` `l2_updated` |
| `0x08` | `CFG_TIMING` | R/W | `0x0000_0204` | `[4:0]` `t_steps` (1..16, default 4); `[11:8]` `horizon` (1..4, default 2); `[16]` `readout_mode` (`0`=Rate, `1`=Membrane) |
| `0x0C` | `CFG_HIER` | R/W | `0x0000_0203` | `[0]` `enable_l1` (default 1); `[1]` `enable_l2` (default 1); `[11:8]` `l2_stride` (default 2) |
| `0x10` | `CFG_LIF_LEAK` | R/W | `0x0000_E000` | `[15:0]` LIF `leak_factor` $\beta$ in UQ0.16 (`57344` = 0.875) |
| `0x14` | `CFG_LIF_VTH` | R/W | `0x0000_8000` | `[23:0]` LIF `threshold` $V_{th}$ in Q8.16 (`32768` = 0.5) |
| `0x18` | `CFG_ALIF_BETA` | R/W | `0xE000_E000` | `[15:0]` ALIF $\beta_u$ (UQ0.16); `[31:16]` ALIF $\beta_b$ (UQ0.16) |
| `0x1C` | `CFG_ALIF_V0` | R/W | `0x0000_8000` | `[23:0]` ALIF base threshold $V_0$ in Q8.16 |
| `0x20` | `CFG_ALIF_RHO` | R/W | `0x0000_0400` | `[15:0]` ALIF adaptation scale $\rho$ in Q4.12 (`1024` = 0.25) |
| `0x24` | `PARAM_LOAD` | W | `0x0000_0000` | `[31:16]` Parameter address; `[15:0]` Signed Q4.12 parameter data (write strobe for runtime weight updates) |
| `0x28` | `PERF_CYC_TOTAL` | R | `0x0000_0000` | `[31:0]` Total inference clock cycles for last run |
| `0x2C` | `PERF_CYC_ENC` | R | `0x0000_0000` | `[31:0]` Sensory encoders + fusion clock cycles |
| `0x30` | `PERF_CYC_L1` | R | `0x0000_0000` | `[31:0]` Level 1 predictor + rollout clock cycles |
| `0x34` | `PERF_CYC_L2` | R | `0x0000_0000` | `[31:0]` Level 2 state/macro-action + predictor rollout cycles |
| `0x3C` | `VERSION_ID` | R | `0x484A_0100` | Constant hardware signature (`"HJ"` v1.0) |

## 2. AXI4-Stream Input Frame Format (`s_axis_*`, 32-bit words)

Total packet length = **777 words** (3,108 bytes). `s_axis_tlast` must be asserted on word index `776`.
- Words `0..767` (768 words): 3,072 bytes of $32\times 32\times 3$ uint8 RGB image (4 bytes per word, little-endian).
- Words `768..774` (7 words): 13 signed Q4.12 proprioception features (2 lanes per 32-bit word; upper 16 bits of word 774 zero-padded).
- Words `775..776` (2 words): 3 signed Q4.12 commanded actions (`[vx_cmd, vy_cmd]` in word 775, `[0, w_cmd]` in word 776 with `TLAST=1`).

**Transaction Protection**: Premature `TLAST` (before word 776) or missing `TLAST` (overflow past word 776) discards the partial frame, keeps `frame_ready = 0`, and asserts `frame_error = 1`.

## 3. AXI4-Stream Output Frame Format (`m_axis_*`, 32-bit words)

Total packet length = **37 words** (held stable until `m_axis_tready` accepts each beat):
- Word `0`: Header `{26'd0, overflow_flag, l2_updated, horizon[3:0]}`
- Words `1..4`: Fused Level 1 latent $z^{(1)}$ (8 Q4.12 lanes, 2 per word)
- Words `5..20`: Level 1 predicted rollout steps $1..4$ (4 words per horizon step)
- Words `21..36`: Level 2 predicted rollout steps $1..4$ (4 words per horizon step, valid when `l2_updated=1`)
