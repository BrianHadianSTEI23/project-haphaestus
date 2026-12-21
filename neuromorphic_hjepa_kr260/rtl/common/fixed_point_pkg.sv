// =============================================================================
// fixed_point_pkg.sv
// Common fixed-point arithmetic package for Neuromorphic H-JEPA Accelerator.
// Bit-for-bit aligned with reference/fixed_point.py.
//
// Numerical Formats:
//   - q4_12_t  : signed 16-bit [15:0], scale 2^12 = 4096, range [-8.0, +7.999756]
//   - q8_16_t  : signed 24-bit [23:0], scale 2^16 = 65536, range [-128.0, +127.999985]
//   - uq0_16_t : unsigned 16-bit [15:0], scale 2^16 = 65536, range [0.0, 0.999985]
//   - acc40_t  : signed 40-bit [39:0], Q16.24 MAC accumulator
//
// Rounding: Round-half-toward-+inf: (val + (1 <<< (S-1))) >>> S
// Overflow: Explicit clamping to format/configurable bounds with overflow flag.
// =============================================================================

package fixed_point_pkg;

    typedef logic signed [15:0] q4_12_t;
    typedef logic signed [23:0] q8_16_t;
    typedef logic        [15:0] uq0_16_t;
    typedef logic signed [39:0] acc40_t;

    localparam logic signed [15:0] Q4_12_MIN = -16'sd32768;
    localparam logic signed [15:0] Q4_12_MAX =  16'sd32767;

    localparam logic signed [23:0] Q8_16_MIN = -24'sd8388608;
    localparam logic signed [23:0] Q8_16_MAX =  24'sd8388607;
    localparam logic signed [23:0] Q8_16_ONE =  24'sd65536;

    localparam logic signed [39:0] ACC40_MIN = -40'sd549755813888;
    localparam logic signed [39:0] ACC40_MAX =  40'sd549755813887;

    // -------------------------------------------------------------------------
    // Saturate wide signed 48-bit value to Q4.12 (16-bit signed)
    // -------------------------------------------------------------------------
    function automatic logic [16:0] sat_q4_12_with_flag(input logic signed [47:0] val);
        logic signed [15:0] res;
        logic ovf;
        begin
            if (val > 48'sd32767) begin
                res = Q4_12_MAX;
                ovf = 1'b1;
            end else if (val < -48'sd32768) begin
                res = Q4_12_MIN;
                ovf = 1'b1;
            end else begin
                res = val[15:0];
                ovf = 1'b0;
            end
            sat_q4_12_with_flag = {ovf, res};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Saturate wide signed 48-bit value to Q8.16 with configurable [u_min, u_max]
    // Returns {overflow_flag, q8_16_val[23:0]} (25 bits)
    // -------------------------------------------------------------------------
    function automatic logic [24:0] sat_q8_16_bounds(
        input logic signed [47:0] val,
        input logic signed [23:0] u_min,
        input logic signed [23:0] u_max
    );
        logic signed [47:0] lo_ext;
        logic signed [47:0] hi_ext;
        logic signed [23:0] res;
        logic ovf;
        begin
            lo_ext = {{24{u_min[23]}}, u_min};
            hi_ext = {{24{u_max[23]}}, u_max};
            if (val > hi_ext) begin
                res = u_max;
                ovf = 1'b1;
            end else if (val < lo_ext) begin
                res = u_min;
                ovf = 1'b1;
            end else begin
                res = val[23:0];
                ovf = 1'b0;
            end
            sat_q8_16_bounds = {ovf, res};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Exact conversion: Q4.12 -> Q8.16 (sign extend + shift left 4)
    // -------------------------------------------------------------------------
    function automatic logic signed [23:0] q4_12_to_q8_16(input logic signed [15:0] val);
        logic signed [23:0] ext;
        begin
            ext = {{8{val[15]}}, val};
            q4_12_to_q8_16 = ext <<< 4;
        end
    endfunction

    // -------------------------------------------------------------------------
    // Rounded + saturated conversion: Q8.16 -> Q4.12 ((val + 8) >>> 4)
    // Returns {ovf, q4_12[15:0]}
    // -------------------------------------------------------------------------
    function automatic logic [16:0] q8_16_to_q4_12_with_flag(input logic signed [23:0] val);
        logic signed [47:0] ext;
        logic signed [47:0] rounded;
        begin
            ext = {{24{val[23]}}, val};
            rounded = (ext + 48'sd8) >>> 4;
            q8_16_to_q4_12_with_flag = sat_q4_12_with_flag(rounded);
        end
    endfunction

    // -------------------------------------------------------------------------
    // Multiply Q8.16 * UQ0.16 -> Q8.16 with round-half-up (+32768) >>> 16
    // Returns {ovf, q8_16[23:0]}
    // -------------------------------------------------------------------------
    function automatic logic [24:0] mul_q8_16_uq0_16_fn(
        input logic signed [23:0] u,
        input logic        [15:0] beta
    );
        logic signed [47:0] u_ext;
        logic signed [47:0] b_ext;
        logic signed [47:0] prod;
        logic signed [47:0] rounded;
        begin
            u_ext   = {{24{u[23]}}, u};
            b_ext   = {32'd0, beta};
            prod    = u_ext * b_ext;
            rounded = (prod + 48'sd32768) >>> 16;
            mul_q8_16_uq0_16_fn = sat_q8_16_bounds(rounded, Q8_16_MIN, Q8_16_MAX);
        end
    endfunction

    // -------------------------------------------------------------------------
    // Multiply Q8.16 * Q4.12 -> Q8.16 with round-half-up (+2048) >>> 12
    // Returns {ovf, q8_16[23:0]}
    // -------------------------------------------------------------------------
    function automatic logic [24:0] mul_q8_16_q4_12_fn(
        input logic signed [23:0] a,
        input logic signed [15:0] b
    );
        logic signed [47:0] a_ext;
        logic signed [47:0] b_ext;
        logic signed [47:0] prod;
        logic signed [47:0] rounded;
        begin
            a_ext   = {{24{a[23]}}, a};
            b_ext   = {{32{b[15]}}, b};
            prod    = a_ext * b_ext;
            rounded = (prod + 48'sd2048) >>> 12;
            mul_q8_16_q4_12_fn = sat_q8_16_bounds(rounded, Q8_16_MIN, Q8_16_MAX);
        end
    endfunction

    // -------------------------------------------------------------------------
    // Convert 40-bit Q16.24 accumulator to Q8.16 current ((acc + 128) >>> 8)
    // Returns {ovf, q8_16[23:0]}
    // -------------------------------------------------------------------------
    function automatic logic [24:0] acc_to_q8_16_fn(input logic signed [39:0] acc);
        logic signed [47:0] acc_ext;
        logic signed [47:0] rounded;
        begin
            acc_ext = {{8{acc[39]}}, acc};
            rounded = (acc_ext + 48'sd128) >>> 8;
            acc_to_q8_16_fn = sat_q8_16_bounds(rounded, Q8_16_MIN, Q8_16_MAX);
        end
    endfunction

    // -------------------------------------------------------------------------
    // Bias Q4.12 -> Q16.24 accumulator alignment (shift left 12)
    // -------------------------------------------------------------------------
    function automatic logic signed [39:0] bias_q4_12_to_acc(input logic signed [15:0] b);
        logic signed [39:0] ext;
        begin
            ext = {{24{b[15]}}, b};
            bias_q4_12_to_acc = ext <<< 12;
        end
    endfunction

endpackage
