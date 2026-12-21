// =============================================================================
// proprio_encoder.sv
// Proprioceptive Encoder (Section 8): Two-layer LIF MLP with signed current
// encoding for robotic state [vx, vy, w, ax, ay, az, wx, wy, wz, v1..v4].
// Parameterized PROPRIO_DIM allows additional features without redesign.
// =============================================================================

module proprio_encoder #(
    parameter int PROPRIO_DIM = 13,
    parameter int HIDDEN_DIM  = 16,
    parameter int LATENT_DIM  = 8,
    parameter W1_FILE  = "parameters/mock_weights/proprio_w1.mem",
    parameter B1_FILE  = "parameters/mock_weights/proprio_b1.mem",
    parameter W2_FILE  = "parameters/mock_weights/proprio_w2.mem",
    parameter B2_FILE  = "parameters/mock_weights/proprio_b2.mem"
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        start,
    input  logic [4:0]                  t_steps,
    input  logic                        readout_mode,
    input  logic [15:0]                 leak_factor,
    input  logic signed [23:0]          threshold,
    input  logic [PROPRIO_DIM*16-1:0]   proprio_in_flat,
    input  logic                        w_we,
    input  logic [1:0]                  w_sel,
    input  logic [11:0]                 w_addr,
    input  logic signed [15:0]          w_data,
    output logic [LATENT_DIM*16-1:0]    proprio_latent_flat,
    output logic [LATENT_DIM*8-1:0]     spike_cnt_flat,
    output logic                        overflow_flag,
    output logic                        busy,
    output logic                        done
);
    spiking_mlp #(
        .IN_DIM      (PROPRIO_DIM),
        .HIDDEN_DIM  (HIDDEN_DIM),
        .OUT_DIM     (LATENT_DIM),
        .IN_IS_SPIKE (0),
        .W1_FILE     (W1_FILE),
        .B1_FILE     (B1_FILE),
        .W2_FILE     (W2_FILE),
        .B2_FILE     (B2_FILE)
    ) u_proprio_mlp (
        .clk            (clk),
        .rst            (rst),
        .start          (start),
        .clear_before   (1'b1),
        .t_steps        (t_steps),
        .readout_mode   (readout_mode),
        .leak_factor    (leak_factor),
        .threshold      (threshold),
        .x_in_flat      (proprio_in_flat),
        .w_we           (w_we),
        .w_sel          (w_sel),
        .w_addr         (w_addr),
        .w_data         (w_data),
        .y_out_flat     (proprio_latent_flat),
        .spike_cnt_flat (spike_cnt_flat),
        .overflow_flag  (overflow_flag),
        .busy           (busy),
        .done           (done)
    );
endmodule
