// =============================================================================
// hierarchical_state_encoder.sv
// Upper-Level Hierarchical State Encoder (Section 12).
// Two-layer LIF MLP with configurable temporal stride (distinct from SNN
// internal simulation time steps T). Pointwise (window=1) by default.
// =============================================================================

module hierarchical_state_encoder #(
    parameter int IN_DIM     = 8,
    parameter int HIDDEN_DIM = 8,
    parameter int OUT_DIM    = 8,
    parameter W1_FILE = "parameters/mock_weights/l2_state_w1.mem",
    parameter B1_FILE = "parameters/mock_weights/l2_state_b1.mem",
    parameter W2_FILE = "parameters/mock_weights/l2_state_w2.mem",
    parameter B2_FILE = "parameters/mock_weights/l2_state_b2.mem"
) (
    input  logic                     clk,
    input  logic                     rst,
    input  logic                     start,
    input  logic [15:0]              hier_tick,      // global hierarchy step counter
    input  logic [3:0]               temporal_stride,// s_l (e.g. 2 for L2, 4 for L3)
    input  logic [4:0]               t_steps,        // internal SNN simulation steps T
    input  logic                     readout_mode,
    input  logic [15:0]              leak_factor,
    input  logic signed [23:0]       threshold,
    input  logic [IN_DIM*16-1:0]     z_lower_flat,
    input  logic                     w_we,
    input  logic [1:0]               w_sel,
    input  logic [11:0]              w_addr,
    input  logic signed [15:0]       w_data,
    output logic [OUT_DIM*16-1:0]    z_upper_flat,
    output logic                     sampled_valid,  // 1 if tick % stride == 0
    output logic                     overflow_flag,
    output logic                     busy,
    output logic                     done
);
    logic [3:0] eff_stride;
    logic       should_sample;
    logic       mlp_start, mlp_done, mlp_busy;
    logic [OUT_DIM*8-1:0] spk_unused;
    logic       skip_done;

    always @(*) begin
        eff_stride    = (temporal_stride == 4'd0) ? 4'd1 : temporal_stride;
        should_sample = ((hier_tick % {12'd0, eff_stride}) == 16'd0);
        mlp_start     = start && should_sample;
    end

    spiking_mlp #(
        .IN_DIM      (IN_DIM),
        .HIDDEN_DIM  (HIDDEN_DIM),
        .OUT_DIM     (OUT_DIM),
        .IN_IS_SPIKE (0),
        .W1_FILE     (W1_FILE),
        .B1_FILE     (B1_FILE),
        .W2_FILE     (W2_FILE),
        .B2_FILE     (B2_FILE)
    ) u_state_mlp (
        .clk            (clk),
        .rst            (rst),
        .start          (mlp_start),
        .clear_before   (1'b1),
        .t_steps        (t_steps),
        .readout_mode   (readout_mode),
        .leak_factor    (leak_factor),
        .threshold      (threshold),
        .x_in_flat      (z_lower_flat),
        .w_we           (w_we),
        .w_sel          (w_sel),
        .w_addr         (w_addr),
        .w_data         (w_data),
        .y_out_flat     (z_upper_flat),
        .spike_cnt_flat (spk_unused),
        .overflow_flag  (overflow_flag),
        .busy           (mlp_busy),
        .done           (mlp_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            skip_done     <= 1'b0;
            sampled_valid <= 1'b0;
        end else begin
            skip_done <= start && !should_sample;
            if (start) sampled_valid <= should_sample;
        end
    end

    assign busy = mlp_busy;
    assign done = mlp_done | skip_done;
endmodule
