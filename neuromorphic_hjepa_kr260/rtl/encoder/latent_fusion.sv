// =============================================================================
// latent_fusion.sv
// Multimodal Latent Fusion (Section 9):
//   z_concat = [z_v, z_p]
//   z_fused  = D(LIF(z_concat * W_f + b_f))
// Elaboration-time dimension check ensures VIS_DIM + PROPRIO_DIM == FUSE_IN_DIM.
// Exact bit-for-bit match with reference/proprio_encoder.py (LatentFusion).
// =============================================================================

module latent_fusion #(
    parameter int VIS_DIM     = 8,
    parameter int PROPRIO_DIM = 8,
    parameter int FUSE_IN_DIM = VIS_DIM + PROPRIO_DIM,
    parameter int LATENT_DIM  = 8,
    parameter W_FILE   = "parameters/mock_weights/fusion_w.mem",
    parameter B_FILE   = "parameters/mock_weights/fusion_b.mem"
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        start,
    input  logic [4:0]                  t_steps,
    input  logic                        readout_mode,
    input  logic [15:0]                 leak_factor,
    input  logic signed [23:0]          threshold,
    input  logic [VIS_DIM*16-1:0]       z_v_flat,
    input  logic [PROPRIO_DIM*16-1:0]   z_p_flat,
    input  logic                        w_we,
    input  logic                        w_sel,   // 0: W_f, 1: b_f
    input  logic [9:0]                  w_addr,
    input  logic signed [15:0]          w_data,
    output logic [LATENT_DIM*16-1:0]    z_fused_flat,
    output logic                        overflow_flag,
    output logic                        busy,
    output logic                        done
);
    import fixed_point_pkg::*;

    // Elaboration-time dimension check (Section 9 requirement)
    initial begin
        if (FUSE_IN_DIM != (VIS_DIM + PROPRIO_DIM)) begin
            $fatal(1, "latent_fusion dimension mismatch: FUSE_IN_DIM (%0d) != VIS_DIM (%0d) + PROPRIO_DIM (%0d)",
                   FUSE_IN_DIM, VIS_DIM, PROPRIO_DIM);
        end
    end

    localparam int W_DEPTH = LATENT_DIM * FUSE_IN_DIM;
    (* ram_style = "distributed" *) logic signed [15:0] w_mem [0:W_DEPTH-1];
    (* ram_style = "distributed" *) logic signed [15:0] b_mem [0:LATENT_DIM-1];

    initial begin
        if (W_FILE != "") $readmemh(W_FILE, w_mem);
        if (B_FILE != "") $readmemh(B_FILE, b_mem);
    end

    logic signed [15:0] x_buf   [0:FUSE_IN_DIM-1];
    logic signed [23:0] u_mem   [0:LATENT_DIM-1];
    logic [7:0]         spk_cnt [0:LATENT_DIM-1];
    logic signed [15:0] out_buf [0:LATENT_DIM-1];

    typedef enum logic [2:0] {S_IDLE, S_MAC, S_LIF, S_READOUT, S_DONE} state_t;
    state_t state;
    integer j_idx, i_idx, k;
    logic [4:0]         t_idx, t_eff_reg;
    logic               rd_mode_reg;
    logic [15:0]        leak_reg;
    logic signed [23:0] vth_reg;
    logic signed [39:0] acc;
    logic               ovf_acc;

    logic [24:0] curr_p, dec_p, pre_p, sub_p;
    logic        spk_c, lif_ovf_c;
    logic signed [23:0] u_next_c;
    logic signed [15:0] cur_x, cur_w;
    logic signed [39:0] prod_ext;
    logic [23:0] rate_num, rate_quot;
    logic [16:0] rd_pack;

    always @(*) begin
        cur_x    = x_buf[i_idx];
        cur_w    = w_mem[j_idx * FUSE_IN_DIM + i_idx];
        prod_ext = {{24{cur_x[15]}}, cur_x} * {{24{cur_w[15]}}, cur_w};

        curr_p   = acc_to_q8_16_fn(acc);
        dec_p    = mul_q8_16_uq0_16_fn(u_mem[j_idx], leak_reg);
        pre_p    = sat_q8_16_bounds({{24{dec_p[23]}}, dec_p[23:0]} + {{24{curr_p[23]}}, curr_p[23:0]}, Q8_16_MIN, Q8_16_MAX);
        spk_c    = ($signed(pre_p[23:0]) >= vth_reg);
        sub_p    = sat_q8_16_bounds({{24{pre_p[23]}}, pre_p[23:0]} - {{24{vth_reg[23]}}, vth_reg}, Q8_16_MIN, Q8_16_MAX);
        u_next_c = spk_c ? sub_p[23:0] : pre_p[23:0];
        lif_ovf_c = curr_p[24] | dec_p[24] | pre_p[24] | (spk_c & sub_p[24]);

        rate_num  = {4'd0, spk_cnt[j_idx], 12'd0};
        rate_quot = rate_num / {19'd0, t_eff_reg};
        if (rd_mode_reg == 1'b0)
            rd_pack = sat_q4_12_with_flag({24'd0, rate_quot});
        else
            rd_pack = q8_16_to_q4_12_with_flag(u_mem[j_idx]);
    end

    genvar g;
    generate
        for (g = 0; g < LATENT_DIM; g = g + 1) begin : gen_out
            assign z_fused_flat[g*16 +: 16] = out_buf[g];
        end
    endgenerate
    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (w_we) begin
            if (!w_sel && w_addr < W_DEPTH) w_mem[w_addr] <= w_data;
            else if (w_sel && w_addr < LATENT_DIM) b_mem[w_addr] <= w_data;
        end

        if (rst) begin
            state <= S_IDLE; done <= 1'b0; overflow_flag <= 1'b0;
            acc <= 40'sd0; ovf_acc <= 1'b0; t_idx <= 5'd0; t_eff_reg <= 5'd4;
            rd_mode_reg <= 1'b0; leak_reg <= 16'd57344; vth_reg <= 24'sd32768;
            j_idx <= 0; i_idx <= 0;
            for (k = 0; k < FUSE_IN_DIM; k = k + 1) x_buf[k] <= 16'sd0;
            for (k = 0; k < LATENT_DIM; k = k + 1) begin
                u_mem[k] <= 24'sd0; spk_cnt[k] <= 8'd0; out_buf[k] <= 16'sd0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    for (k = 0; k < VIS_DIM; k = k + 1)
                        x_buf[k] <= $signed(z_v_flat[k*16 +: 16]);
                    for (k = 0; k < PROPRIO_DIM; k = k + 1)
                        x_buf[VIS_DIM + k] <= $signed(z_p_flat[k*16 +: 16]);
                    for (k = 0; k < LATENT_DIM; k = k + 1) begin
                        u_mem[k] <= 24'sd0; spk_cnt[k] <= 8'd0;
                    end
                    t_eff_reg <= (t_steps == 5'd0) ? 5'd1 : t_steps;
                    rd_mode_reg <= readout_mode; leak_reg <= leak_factor; vth_reg <= threshold;
                    t_idx <= 5'd0; j_idx <= 0; i_idx <= 0;
                    acc <= bias_q4_12_to_acc(b_mem[0]); ovf_acc <= 1'b0; overflow_flag <= 1'b0;
                    state <= S_MAC;
                end
                S_MAC: begin
                    acc <= acc + prod_ext;
                    if (i_idx == FUSE_IN_DIM - 1) begin i_idx <= 0; state <= S_LIF; end
                    else i_idx <= i_idx + 1;
                end
                S_LIF: begin
                    u_mem[j_idx] <= u_next_c;
                    if (spk_c) spk_cnt[j_idx] <= spk_cnt[j_idx] + 8'd1;
                    ovf_acc <= ovf_acc | lif_ovf_c;
                    if (j_idx == LATENT_DIM - 1) begin
                        if (t_idx == t_eff_reg - 5'd1) begin j_idx <= 0; state <= S_READOUT; end
                        else begin
                            t_idx <= t_idx + 5'd1; j_idx <= 0; i_idx <= 0;
                            acc <= bias_q4_12_to_acc(b_mem[0]); state <= S_MAC;
                        end
                    end else begin
                        j_idx <= j_idx + 1; i_idx <= 0;
                        acc <= bias_q4_12_to_acc(b_mem[j_idx + 1]); state <= S_MAC;
                    end
                end
                S_READOUT: begin
                    out_buf[j_idx] <= rd_pack[15:0];
                    ovf_acc <= ovf_acc | rd_pack[16];
                    if (j_idx == LATENT_DIM - 1) begin
                        overflow_flag <= ovf_acc | rd_pack[16]; state <= S_DONE;
                    end else j_idx <= j_idx + 1;
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
