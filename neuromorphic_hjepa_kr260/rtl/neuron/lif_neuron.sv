// =============================================================================
// lif_neuron.sv
// Leaky Integrate-and-Fire (LIF) neuron with subtractive reset (Section 5).
//
// Equations:
//   u_dec        = round_sat_q8_16(leak_factor * u[t])
//   u_pre[t+1]   = sat_q8_16(u_dec + input_current)
//   spike_out    = (u_pre[t+1] >= threshold) ? 1'b1 : 1'b0
//   u[t+1]       = spike_out ? sat_q8_16(u_pre[t+1] - threshold) : u_pre[t+1]
//
// Persistent membrane potential between simulation steps.
// Exact bit-for-bit match with reference/lif_neuron.py.
// =============================================================================

module lif_neuron #(
    parameter logic signed [23:0] U_MIN = -24'sd8388608,
    parameter logic signed [23:0] U_MAX =  24'sd8388607
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               enable,
    input  logic signed [23:0] input_current,           // Q8.16
    input  logic        [15:0] leak_factor,             // UQ0.16
    input  logic signed [23:0] threshold,               // Q8.16
    input  logic signed [23:0] membrane_initialization, // Q8.16
    input  logic               clear_state,
    output logic               spike_out,
    output logic signed [23:0] membrane_out,            // Q8.16
    output logic               overflow_flag,
    output logic               valid_out
);
    import fixed_point_pkg::*;

    logic signed [23:0] u_reg;
    logic signed [23:0] u_dec;
    logic               ovf_mul;
    logic signed [23:0] u_pre;
    logic               ovf_add;
    logic signed [23:0] u_sub;
    logic               ovf_sub;
    logic               spike_comb;
    logic signed [23:0] u_next;
    logic               ovf_comb;
    logic        [24:0] init_clamped;

    // Membrane decay: u_reg (Q8.16) * leak_factor (UQ0.16) -> Q8.16
    fixed_multiplier #(
        .A_WIDTH    (24),
        .B_WIDTH    (16),
        .B_UNSIGNED (1),
        .OUT_WIDTH  (24),
        .SHIFT      (16)
    ) u_mul_leak (
        .a        (u_reg),
        .b        (leak_factor),
        .result   (u_dec),
        .overflow (ovf_mul)
    );

    // Integration: u_pre = sat(u_dec + input_current)
    saturating_add #(
        .WIDTH (24)
    ) u_add_curr (
        .a        (u_dec),
        .b        (input_current),
        .sub      (1'b0),
        .min_val  (U_MIN),
        .max_val  (U_MAX),
        .result   (u_pre),
        .overflow (ovf_add)
    );

    // Subtractive reset candidate: u_sub = sat(u_pre - threshold)
    saturating_add #(
        .WIDTH (24)
    ) u_sub_th (
        .a        (u_pre),
        .b        (threshold),
        .sub      (1'b1),
        .min_val  (U_MIN),
        .max_val  (U_MAX),
        .result   (u_sub),
        .overflow (ovf_sub)
    );

    always_comb begin
        spike_comb   = (u_pre >= threshold);
        u_next       = spike_comb ? u_sub : u_pre;
        ovf_comb     = ovf_mul | ovf_add | (spike_comb & ovf_sub);
        init_clamped = sat_q8_16_bounds({{24{membrane_initialization[23]}}, membrane_initialization}, U_MIN, U_MAX);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            u_reg         <= 24'sd0;
            spike_out     <= 1'b0;
            membrane_out  <= 24'sd0;
            overflow_flag <= 1'b0;
            valid_out     <= 1'b0;
        end else if (clear_state) begin
            u_reg         <= init_clamped[23:0];
            spike_out     <= 1'b0;
            membrane_out  <= init_clamped[23:0];
            overflow_flag <= 1'b0;
            valid_out     <= 1'b0;
        end else if (enable) begin
            u_reg         <= u_next;
            spike_out     <= spike_comb;
            membrane_out  <= u_next;
            overflow_flag <= ovf_comb;
            valid_out     <= 1'b1;
        end else begin
            valid_out     <= 1'b0;
        end
    end
endmodule
