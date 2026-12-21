# Fixed-Point Arithmetic Specification

Shared identically by `rtl/common/fixed_point_pkg.sv` and `reference/fixed_point.py`.

## 1. Data Formats

| Type Name | Bit Width | Signedness | Integer Bits (incl. sign) | Frac Bits | Scale | Exact Min | Exact Max | Usage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `q4_12_t` | 16 | Signed | 4 | 12 | $2^{12}=4096$ | $-8.0$ (`-32768`) | $+7.999756$ (`+32767`) | Weights, biases, continuous inputs, decoded latents, ALIF $\rho$ |
| `q8_16_t` | 24 | Signed | 8 | 16 | $2^{16}=65536$ | $-128.0$ (`-8388608`) | $+127.999985$ (`+8388607`) | Membrane potentials $u$, thresholds $V_{th}$, currents $I$, ALIF trace $b$ |
| `uq0_16_t` | 16 | Unsigned | 0 | 16 | $2^{16}=65536$ | $0.0$ (`0`) | $+0.999985$ (`65535`) | Leakage coefficients $\beta, \beta_u, \beta_b$ |
| `acc40_t` | 40 | Signed | 16 | 24 | $2^{24}=16777216$ | $-32768.0$ | $+32767.99999994$ | Synaptic MAC accumulators |

## 2. Exact Bit-Position Operations

1. **Q4.12 $\to$ Q8.16 Sign-Extension**:
   `q8_16 = {{8{val[15]}}, val} <<< 4` (bits `[15:0]` placed into `[19:4]`, zero-filled `[3:0]`, sign-extended `[23:20]`). Exact, zero error.
2. **Q8.16 $\to$ Q4.12 Conversion (Membrane Readout)**:
   Sign-extend `val[23:0]` to 48 bits, add `+8` ($2^3$, half-LSB of shift 4), arithmetic right-shift `>>> 4`, clamp to `[-32768, +32767]`, assert `overflow` if clamped.
3. **Membrane Decay (`Q8.16 * UQ0.16 -> Q8.16`)**:
   - Sign-extend `u[23:0]` to 48-bit signed; zero-extend `beta[15:0]` to 48-bit signed.
   - Product occupies bits `[40:0]` in Q8.32.
   - Add `+32768` ($2^{15}$), arithmetic right-shift `>>> 16`, saturate to `[U_MIN, U_MAX]` (default `[-8388608, +8388607]`).
4. **ALIF Threshold Scaling (`Q8.16 * Q4.12 -> Q8.16`)**:
   - Sign-extend `b[23:0]` and `rho[15:0]` to 48-bit signed.
   - Product occupies bits `[39:0]` in Q12.28.
   - Add `+2048` ($2^{11}$), arithmetic right-shift `>>> 12`, saturate to Q8.16.
5. **Continuous Synaptic MAC (`Q4.12 * Q4.12 -> Q16.24 -> Q8.16`)**:
   - Initialize 40-bit `acc` with `{{24{bias[15]}}, bias} <<< 12` (aligns Q4.12 bias to Q16.24).
   - For each input $i$: multiply signed 16-bit $x_i$ and $w_{ji}$ to 32-bit Q8.24, sign-extend to 40-bit, add to `acc`.
   - Convert final `acc` to Q8.16 current: `(sign_ext_48(acc) + 128) >>> 8`, saturate to Q8.16.
6. **Binary Spike Synaptic Accumulation (Zero DSPs)**:
   - For binary spike $s_i \in \{0,1\}$: if $s_i = 1$, add `{{24{w[15]}}, w} <<< 12` to `acc`; else add `0`.
   - Uses pure LUT adders/muxes and yields the exact same Q16.24 alignment as $1.0_{Q4.12} \times w_{ji}$.
7. **Saturating Addition & Subtraction**:
   - Sign-extend both operands by 1 MSB bit (`[WIDTH:0]`), compute `a_ext +/- b_ext`, compare against extended `[min_val, max_val]`, clamp and set `overflow = 1'b1` on out-of-bounds.
8. **Rounding Rule Consistency**:
   - Both SystemVerilog signed `>>> S` and Python signed `>> S` implement arithmetic floor division by $2^S$. Adding `+(1 << (S-1))` prior to shifting yields deterministic **round-half-toward-$+\infty$** with 0-LSB discrepancy between Python and RTL across all signed ranges.
