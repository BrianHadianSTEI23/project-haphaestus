// =============================================================================
// action_modulation.sv
// Action-Conditioned Current Modulation (Section 13.4).
// Proposed neuromorphic replacement for continuous AdaLN:
//   g(a_t)   = a_t * W_g + b_g  (in Q8.16)
//   I_mod[t] = sat_q8_16(I_attention[t] + (mod_enable ? g(a_t) : 0))
// =============================================================================

module action_modulation #(
    parameter logic signed [23:0] U_MIN = -24'sd8388608,
    parameter logic signed [23:0] U_MAX =  24'sd8388607
) (
    input  logic               mod_enable,
    input  logic signed [23:0] i_attention, // Q8.16
    input  logic signed [23:0] g_action,    // Q8.16
    output logic signed [23:0] i_mod_out,   // Q8.16
    output logic               overflow
);
    logic signed [23:0] eff_g;
    assign eff_g = mod_enable ? g_action : 24'sd0;

    saturating_add #(.WIDTH(24)) u_mod_add (
        .a        (i_attention),
        .b        (eff_g),
        .sub      (1'b0),
        .min_val  (U_MIN),
        .max_val  (U_MAX),
        .result   (i_mod_out),
        .overflow (overflow)
    );
endmodule
