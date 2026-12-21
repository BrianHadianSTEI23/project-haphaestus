"""
Fixed-point arithmetic golden reference for Neuromorphic H-JEPA Accelerator (KR260).

Exact numerical formats (bit-for-bit identical to rtl/common/fixed_point_pkg.sv):
  - Q4.12  (signed 16-bit):   weights, continuous inputs, decoded latents. Scale = 2^12 = 4096.
                              Range: [-32768, +32767] -> [-8.0, +7.999755859375]
  - Q8.16  (signed 24-bit):   membrane potentials, thresholds, synaptic currents. Scale = 2^16 = 65536.
                              Range: [-8388608, +8388607] -> [-128.0, +127.99998474121094]
  - UQ0.16 (unsigned 16-bit): leakage coefficients beta in [0, 1). Scale = 2^16 = 65536.
                              Range: [0, 65535] -> [0.0, 0.9999847412109375]
  - Q16.24 (signed 40-bit):   MAC accumulators. Scale = 2^24 = 16777216.

Rounding rule:
  Round-half-toward-+inf (arithmetic right shift after adding half-LSB):
      round_shift(x, s) = (x + (1 << (s - 1))) >> s   (for s > 0)
  In SystemVerilog two's-complement arithmetic: (x + (1 <<< (s-1))) >>> s.
  Both Python arbitrary-precision >> and SV signed >>> perform floor division by 2^s,
  guaranteeing 100% bit-exact agreement for positive and negative values.
"""

from __future__ import annotations

Q4_12_FRAC = 12
Q4_12_SCALE = 1 << Q4_12_FRAC
Q4_12_MIN = -(1 << 15)       # -32768
Q4_12_MAX = (1 << 15) - 1    # +32767

Q8_16_FRAC = 16
Q8_16_SCALE = 1 << Q8_16_FRAC
Q8_16_MIN = -(1 << 23)       # -8388608
Q8_16_MAX = (1 << 23) - 1    # +8388607

UQ0_16_FRAC = 16
UQ0_16_SCALE = 1 << UQ0_16_FRAC
UQ0_16_MIN = 0
UQ0_16_MAX = (1 << 16) - 1   # 65535

ACC_MIN = -(1 << 39)
ACC_MAX = (1 << 39) - 1


def sat_q4_12(val: int) -> tuple[int, bool]:
    """Saturate integer to signed 16-bit Q4.12; returns (clamped, overflow)."""
    if val > Q4_12_MAX:
        return Q4_12_MAX, True
    if val < Q4_12_MIN:
        return Q4_12_MIN, True
    return int(val), False


def sat_q8_16(val: int, u_min: int = Q8_16_MIN, u_max: int = Q8_16_MAX) -> tuple[int, bool]:
    """Saturate integer to signed 24-bit Q8.16 (or configurable [u_min, u_max])."""
    lo = max(Q8_16_MIN, int(u_min))
    hi = min(Q8_16_MAX, int(u_max))
    if val > hi:
        return hi, True
    if val < lo:
        return lo, True
    return int(val), False


def sat_acc(val: int) -> tuple[int, bool]:
    """Saturate integer to signed 40-bit accumulator."""
    if val > ACC_MAX:
        return ACC_MAX, True
    if val < ACC_MIN:
        return ACC_MIN, True
    return int(val), False


def float_to_q4_12(x: float) -> int:
    """Quantize float to Q4.12 using round-half-up + saturation."""
    raw = int(round(x * Q4_12_SCALE))
    v, _ = sat_q4_12(raw)
    return v


def q4_12_to_float(raw: int) -> float:
    return float(raw) / Q4_12_SCALE


def float_to_q8_16(x: float) -> int:
    raw = int(round(x * Q8_16_SCALE))
    v, _ = sat_q8_16(raw)
    return v


def q8_16_to_float(raw: int) -> float:
    return float(raw) / Q8_16_SCALE


def float_to_uq0_16(x: float) -> int:
    raw = int(round(x * UQ0_16_SCALE))
    if raw < UQ0_16_MIN:
        return UQ0_16_MIN
    if raw > UQ0_16_MAX:
        return UQ0_16_MAX
    return raw


def q4_12_to_q8_16(val: int) -> int:
    """Exact sign-extension + left shift by 4 bits (Q4.12 -> Q8.16)."""
    v, _ = sat_q4_12(val)
    return v << 4


def q8_16_to_q4_12(val: int) -> tuple[int, bool]:
    """Convert Q8.16 to Q4.12 with round-half-up (+8) >>> 4 and saturation."""
    rounded = (int(val) + 8) >> 4
    return sat_q4_12(rounded)


def sat_add_q8_16(a: int, b: int, u_min: int = Q8_16_MIN, u_max: int = Q8_16_MAX) -> tuple[int, bool]:
    """Saturating addition in Q8.16."""
    return sat_q8_16(int(a) + int(b), u_min=u_min, u_max=u_max)


def sat_sub_q8_16(a: int, b: int, u_min: int = Q8_16_MIN, u_max: int = Q8_16_MAX) -> tuple[int, bool]:
    """Saturating subtraction in Q8.16."""
    return sat_q8_16(int(a) - int(b), u_min=u_min, u_max=u_max)


def sat_add_q4_12(a: int, b: int) -> tuple[int, bool]:
    """Saturating addition in Q4.12."""
    return sat_q4_12(int(a) + int(b))


def mul_q8_16_uq0_16(u: int, beta: int) -> tuple[int, bool]:
    """
    Multiply signed Q8.16 membrane potential by unsigned Q0.16 leak factor.
    Bit positions:
      u    : signed 24-bit [23:0], Q8.16
      beta : unsigned 16-bit [15:0], UQ0.16 (zero-extended to 17-bit signed)
      prod : signed 41-bit [40:0], Q8.32
      round: (prod + 32768) >> 16 -> Q8.16, saturate to 24-bit signed.
    """
    prod = int(u) * int(beta & 0xFFFF)
    rounded = (prod + (1 << 15)) >> 16
    return sat_q8_16(rounded)


def mul_q8_16_q4_12(a: int, b: int) -> tuple[int, bool]:
    """
    Multiply signed Q8.16 by signed Q4.12 -> Q8.16.
    Used for ALIF rho * b_j[t].
    Bit positions:
      a    : signed 24-bit, Q8.16
      b    : signed 16-bit, Q4.12
      prod : signed 40-bit, Q12.28
      round: (prod + 2048) >> 12 -> Q8.16, saturate to 24-bit signed.
    """
    prod = int(a) * int(b)
    rounded = (prod + (1 << 11)) >> 12
    return sat_q8_16(rounded)


def mul_q4_12_q4_12_to_acc(a: int, b: int) -> int:
    """
    Multiply signed Q4.12 by signed Q4.12 -> signed Q8.24 (exact 32-bit product).
    Accumulated into 40-bit signed Q16.24 accumulator.
    """
    return int(a) * int(b)


def acc_to_q8_16(acc: int) -> tuple[int, bool]:
    """
    Convert 40-bit signed Q16.24 accumulator to signed 24-bit Q8.16 current.
    Bit positions:
      acc  : signed 40-bit, Q16.24
      round: (acc + 128) >> 8 -> Q8.16, saturate to 24-bit signed.
    """
    rounded = (int(acc) + (1 << 7)) >> 8
    return sat_q8_16(rounded)


def bias_q4_12_to_acc(bias_q4_12: int) -> int:
    """Shift Q4.12 bias left by 12 bits to align with Q16.24 accumulator."""
    return int(bias_q4_12) << 12


def rate_encode_step(x_int: int, t: int, phase: int, T: int) -> int:
    """
    Deterministic rate coding over T steps (Section 6.2):
      s[t] = 1 if ((t * x_int + phase) % T) < x_int else 0
    where x_int in [0, T].
    """
    if T <= 0:
        return 0
    xi = max(0, min(int(T), int(x_int)))
    return 1 if ((int(t) * xi + int(phase)) % int(T)) < xi else 0


def pixel_to_x_int(pixel_u8: int, T: int) -> int:
    """
    Map 8-bit pixel intensity [0, 255] to integer x_int in [0, T]:
      x_int = (pixel_u8 * T + 128) >> 8
    """
    val = (int(pixel_u8) * int(T) + 128) >> 8
    return max(0, min(int(T), val))


def to_hex_signed(val: int, bits: int) -> str:
    """Format signed integer as two's-complement uppercase hex string for Verilog $readmemh."""
    mask = (1 << bits) - 1
    width = (bits + 3) // 4
    return f"{val & mask:0{width}X}"
