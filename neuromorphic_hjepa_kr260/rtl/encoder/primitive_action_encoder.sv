// =============================================================================
// primitive_action_encoder.sv
// Primitive Action Encoder (Section 10): Two-layer LIF MLP encoding commanded
// Mecanum actions [vx_cmd, vy_cmd, w_cmd] (or 7-dim with wheel velocities).
// Preserves separation between commanded action and measured proprioception.
// =============================================================================

module primitive_action_encoder #(
    parameter int ACTION_DIM = 3,
    parameter int HIDDEN_DIM = 8,
    parameter int LATENT_DIM = 8,
    parameter W1_FILE = "parameters/mock_weights/prim_act_w1.mem",
    parameter B1_FILE = "parameters/mock_weights/prim_act_b1.mem",
    parameter W2_FILE = "parameters/mock_weights/prim_act_w2.mem",
    parameter B2_FILE = "parameters/mock_weights/prim_act_b2.mem"
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        start,
    input  logic [4:0]                  t_steps,
    input  logic                        readout_mode,
    input  logic [15:0]                 leak_factor,
    input  logic signed [23:0]          threshold,
    input  logic [ACTION_DIM*16-1:0]    action_in_flat,
    input  logic                        w_we,
    input  logic [1:0]                  w_sel,
    input  logic [11:0]                 w_addr,
    input  logic signed [15:0]          w_data,
    output logic [LATENT_DIM*16-1:0]    action_latent_flat,
    output logic [LATENT_DIM*8-1:0]     spike_cnt_flat,
    output logic                        overflow_flag,
    output logic                        busy,
    output logic                        done
);
    spiking_mlp #(
        .IN_DIM      (ACTION_DIM),
        .HIDDEN_DIM  (HIDDEN_DIM),
        .OUT_DIM     (LATENT_DIM),
        .IN_IS_SPIKE (0),
        .W1_FILE     (W1_FILE),
        .B1_FILE     (B1_FILE),
        .W2_FILE     (W2_FILE),
        .B2_FILE     (B2_FILE)
    ) u_action_mlp (
        .clk            (clk),
        .rst            (rst),
        .start          (start),
        .clear_before   (1'b1),
        .t_steps        (t_steps),
        .readout_mode   (readout_mode),
        .leak_factor    (leak_factor),
        .threshold      (threshold),
        .x_in_flat      (action_in_flat),
        .w_we           (w_we),
        .w_sel          (w_sel),
        .w_addr         (w_addr),
        .w_data         (w_data),
        .y_out_flat     (action_latent_flat),
        .spike_cnt_flat (spike_cnt_flat),
        .overflow_flag  (overflow_flag),
        .busy           (busy),
        .done           (done)
    );
endmodule
