// =============================================================================
// input_encoder.sv
// Configurable SNN Input Encoder (Section 6):
//   - mode = 0: Signed current encoding (I_in = q4_12_to_q8_16(x_in))
//   - mode = 1: Deterministic rate coding over T steps:
//       x_int = clamp(((pixel_u8 * T) + 128) >> 8, 0, T)
//       s[t]  = (((t * x_int + phase) % T) < x_int) ? 1'b1 : 1'b0
//
// Replaceable interface so latency/temporal/delta encodings can be swapped in.
// Exact bit-for-bit match with reference/fixed_point.py.
// =============================================================================

module input_encoder (
    input  logic               mode,        // 0: signed current, 1: rate coding
    input  logic signed [15:0] x_q4_12,     // signed Q4.12 input (mode 0)
    input  logic        [7:0]  pixel_u8,    // normalized nonnegative pixel [0..255] (mode 1)
    input  logic        [4:0]  t_step,      // current simulation step t in [0..T-1]
    input  logic        [4:0]  t_total,     // total simulation steps T (1..16)
    input  logic        [4:0]  phase,       // configurable phase offset p
    output logic signed [23:0] current_out, // Q8.16 signed current (mode 0)
    output logic               spike_out    // binary spike (mode 1)
);
    import fixed_point_pkg::*;

    logic [12:0] scaled_px;
    logic [4:0]  x_int;
    logic [9:0]  prod_tx;
    logic [9:0]  mod_val;
    logic [4:0]  t_eff;

    always @(*) begin
        t_eff = (t_total == 5'd0) ? 5'd1 : t_total;
        current_out = q4_12_to_q8_16(x_q4_12);

        // x_int = clamp((pixel_u8 * T + 128) >> 8, 0, T)
        scaled_px = ({5'd0, pixel_u8} * {8'd0, t_eff}) + 13'd128;
        if (scaled_px[12:8] > t_eff)
            x_int = t_eff;
        else
            x_int = scaled_px[12:8];

        // ((t * x_int + phase) % T) < x_int
        prod_tx = ({5'd0, t_step} * {5'd0, x_int}) + {5'd0, phase};
        mod_val = prod_tx % {5'd0, t_eff};
        spike_out = mode ? (mod_val < {5'd0, x_int}) : 1'b0;
    end
endmodule
