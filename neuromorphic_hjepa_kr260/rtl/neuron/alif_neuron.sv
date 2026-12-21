// =============================================================================
// alif_neuron.sv
// Adaptive Leaky Integrate-and-Fire (ALIF) neuron (Section 11).
//
// Explicit Update Ordering (matches reference/alif_neuron.py bit-for-bit):
//   1. u_dec      = round_sat_q8_16(beta_u * u[t])
//   2. u_pre      = sat_q8_16(u_dec + input_current)
//   3. b_dec      = round_sat_q8_16(beta_b * b[t])
//   4. b_next     = sat_q8_16(b_dec + (prev_spike ? Q8_16_ONE : 0), 0, U_MAX)
//   5. rho_b      = round_sat_q8_16(rho * b_next)
//   6. v_th_eff   = sat_q8_16(v_base + rho_b)
//   7. spike_out  = (u_pre >= v_th_eff) ? 1'b1 : 1'b0
//   8. u_next     = spike_out ? sat_q8_16(u_pre - v_th_eff) : u_pre
// =============================================================================

module alif_neuron #(
    parameter logic signed [23:0] U_MIN = -24'sd8388608,
    parameter logic signed [23:0] U_MAX =  24'sd8388607
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               enable,
    input  logic signed [23:0] input_current,           // Q8.16
    input  logic        [15:0] beta_u,                  // UQ0.16
    input  logic        [15:0] beta_b,                  // UQ0.16
    input  logic signed [23:0] v_base,                  // Q8.16
    input  logic signed [15:0] rho,                     // Q4.12
    input  logic signed [23:0] membrane_initialization, // Q8.16
    input  logic               clear_state,
    output logic               spike_out,
    output logic signed [23:0] membrane_out,            // Q8.16
    output logic signed [23:0] adapt_trace_out,         // Q8.16
    output logic signed [23:0] eff_threshold_out,       // Q8.16
    output logic               overflow_flag,
    output logic               valid_out
);
    import fixed_point_pkg::*;

    logic signed [23:0] u_reg;
    logic signed [23:0] b_reg;
    logic               prev_spike_reg;

    logic signed [23:0] u_dec, u_pre, u_sub, u_next;
    logic signed [23:0] b_dec, b_next, rho_b, v_th_eff;
    logic ovf1, ovf2, ovf3, ovf4, ovf5, ovf6, ovf7;
    logic spike_comb, ovf_comb;
    logic [24:0] init_clamped;

    // 1. u_dec = beta_u * u_reg
    fixed_multiplier #(.A_WIDTH(24), .B_WIDTH(16), .B_UNSIGNED(1), .OUT_WIDTH(24), .SHIFT(16))
        u_mul_u (.a(u_reg), .b(beta_u), .result(u_dec), .overflow(ovf1));

    // 2. u_pre = sat(u_dec + input_current)
    saturating_add #(.WIDTH(24))
        u_add_u (.a(u_dec), .b(input_current), .sub(1'b0), .min_val(U_MIN), .max_val(U_MAX), .result(u_pre), .overflow(ovf2));

    // 3. b_dec = beta_b * b_reg
    fixed_multiplier #(.A_WIDTH(24), .B_WIDTH(16), .B_UNSIGNED(1), .OUT_WIDTH(24), .SHIFT(16))
        u_mul_b (.a(b_reg), .b(beta_b), .result(b_dec), .overflow(ovf3));

    // 4. b_next = sat(b_dec + prev_spike, 0, U_MAX)
    logic signed [23:0] spk_inc;
    assign spk_inc = prev_spike_reg ? 24'sd65536 : 24'sd0;
    saturating_add #(.WIDTH(24))
        u_add_b (.a(b_dec), .b(spk_inc), .sub(1'b0), .min_val(24'sd0), .max_val(U_MAX), .result(b_next), .overflow(ovf4));

    // 5. rho_b = rho * b_next (Q8.16 * Q4.12 -> Q8.16)
    fixed_multiplier #(.A_WIDTH(24), .B_WIDTH(16), .B_UNSIGNED(0), .OUT_WIDTH(24), .SHIFT(12))
        u_mul_rho (.a(b_next), .b(rho), .result(rho_b), .overflow(ovf5));

    // 6. v_th_eff = sat(v_base + rho_b)
    saturating_add #(.WIDTH(24))
        u_add_vth (.a(v_base), .b(rho_b), .sub(1'b0), .min_val(U_MIN), .max_val(U_MAX), .result(v_th_eff), .overflow(ovf6));

    // 7-8. spike & subtractive reset
    saturating_add #(.WIDTH(24))
        u_sub_u (.a(u_pre), .b(v_th_eff), .sub(1'b1), .min_val(U_MIN), .max_val(U_MAX), .result(u_sub), .overflow(ovf7));

    always_comb begin
        spike_comb   = (u_pre >= v_th_eff);
        u_next       = spike_comb ? u_sub : u_pre;
        ovf_comb     = ovf1 | ovf2 | ovf3 | ovf4 | ovf5 | ovf6 | (spike_comb & ovf7);
        init_clamped = sat_q8_16_bounds({{24{membrane_initialization[23]}}, membrane_initialization}, U_MIN, U_MAX);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            u_reg             <= 24'sd0;
            b_reg             <= 24'sd0;
            prev_spike_reg    <= 1'b0;
            spike_out         <= 1'b0;
            membrane_out      <= 24'sd0;
            adapt_trace_out   <= 24'sd0;
            eff_threshold_out <= 24'sd0;
            overflow_flag     <= 1'b0;
            valid_out         <= 1'b0;
        end else if (clear_state) begin
            u_reg             <= init_clamped[23:0];
            b_reg             <= 24'sd0;
            prev_spike_reg    <= 1'b0;
            spike_out         <= 1'b0;
            membrane_out      <= init_clamped[23:0];
            adapt_trace_out   <= 24'sd0;
            eff_threshold_out <= v_base;
            overflow_flag     <= 1'b0;
            valid_out         <= 1'b0;
        end else if (enable) begin
            u_reg             <= u_next;
            b_reg             <= b_next;
            prev_spike_reg    <= spike_comb;
            spike_out         <= spike_comb;
            membrane_out      <= u_next;
            adapt_trace_out   <= b_next;
            eff_threshold_out <= v_th_eff;
            overflow_flag     <= ovf_comb;
            valid_out         <= 1'b1;
        end else begin
            valid_out         <= 1'b0;
        end
    end
endmodule
