// =============================================================================
// spiking_residual.sv
// Spike-Driven Current-Domain Residual Connection (Section 7.4):
//   I_res[t] = sat_q8_16(I_main[t] + I_skip[t])
//   Y[t]     = LIF(I_res[t])
// Exact bit-for-bit match with reference/spiking_residual.py.
// =============================================================================

module spiking_residual #(
    parameter logic signed [23:0] U_MIN = -24'sd8388608,
    parameter logic signed [23:0] U_MAX =  24'sd8388607
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               enable,
    input  logic               clear_state,
    input  logic signed [23:0] i_main,       // Q8.16
    input  logic signed [23:0] i_skip,       // Q8.16
    input  logic        [15:0] leak_factor,  // UQ0.16
    input  logic signed [23:0] threshold,    // Q8.16
    output logic               spike_out,
    output logic signed [23:0] membrane_out,
    output logic               overflow_flag,
    output logic               valid_out
);
    logic signed [23:0] i_res;
    logic               ovf_add;
    logic               ovf_lif;

    saturating_add #(.WIDTH(24)) u_res_add (
        .a        (i_main),
        .b        (i_skip),
        .sub      (1'b0),
        .min_val  (U_MIN),
        .max_val  (U_MAX),
        .result   (i_res),
        .overflow (ovf_add)
    );

    lif_neuron #(.U_MIN(U_MIN), .U_MAX(U_MAX)) u_res_lif (
        .clk                     (clk),
        .rst                     (rst),
        .enable                  (enable),
        .input_current           (i_res),
        .leak_factor             (leak_factor),
        .threshold               (threshold),
        .membrane_initialization (24'sd0),
        .clear_state             (clear_state),
        .spike_out               (spike_out),
        .membrane_out            (membrane_out),
        .overflow_flag           (ovf_lif),
        .valid_out               (valid_out)
    );

    assign overflow_flag = ovf_add | ovf_lif;
endmodule
