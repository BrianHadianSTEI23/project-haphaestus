// =============================================================================
// spiking_visual_encoder.sv
// Compact SpikingResformer-Inspired Visual Encoder (Section 7).
//   1. Rate-coded Spiking Patch Embedding + Positional Encoding (32x32x3 -> 64x16)
//   2. Spiking Q/K/V Projections + Non-Causal Binary Spike Attention
//   3. Spike-Driven Current-Domain Residual + 2-Layer LIF MLP + Residual
//   4. Global Spatial-Temporal Spike Readout: r_c = (sum_{t,n} s << 12) / (T*N)
//   5. Visual Projector (2-Layer LIF MLP: 16 -> 16 -> 8) -> visual_latent
//
// Time-multiplexed single-engine design for minimal KR260 LUT/DSP footprint.
// Exact bit-for-bit match with reference/visual_encoder.py.
// =============================================================================

module spiking_visual_encoder #(
    parameter int IMG_H      = 32,
    parameter int IMG_W      = 32,
    parameter int IMG_C      = 3,
    parameter int PATCH_P    = 4,
    parameter int VIS_CH     = 16,
    parameter int LATENT_DIM = 8,
    parameter int N_PATCHES  = (IMG_H / PATCH_P) * (IMG_W / PATCH_P),
    parameter WDIR    = "parameters/mock_weights"
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        start,
    input  logic [4:0]                  t_steps,
    input  logic [4:0]                  phase,
    input  logic                        readout_mode,
    input  logic [15:0]                 leak_factor,
    input  logic signed [23:0]          threshold,

    // RGB Image BRAM interface (combinational read: addr -> data)
    output logic [11:0]                 img_rd_addr,
    input  logic [7:0]                  img_rd_data,

    // Outputs
    output logic [LATENT_DIM*16-1:0]    visual_latent_flat,
    output logic [VIS_CH*16-1:0]        global_readout_flat,
    output logic                        overflow_flag,
    output logic                        busy,
    output logic                        done
);
    import fixed_point_pkg::*;

    localparam int TOK_CH = N_PATCHES * VIS_CH;

    // Visual Block Parameter Memories
    (* ram_style = "distributed" *) logic signed [15:0] wq_mem   [0:VIS_CH*VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] bq_mem   [0:VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] wk_mem   [0:VIS_CH*VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] bk_mem   [0:VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] wv_mem   [0:VIS_CH*VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] bv_mem   [0:VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] mlp1w    [0:VIS_CH*VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] mlp1b    [0:VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] mlp2w    [0:VIS_CH*VIS_CH-1];
    (* ram_style = "distributed" *) logic signed [15:0] mlp2b    [0:VIS_CH-1];

    initial begin
        if (WDIR != "") begin
            $readmemh({WDIR, "/vis_attn_wq.mem"}, wq_mem);
            $readmemh({WDIR, "/vis_attn_bq.mem"}, bq_mem);
            $readmemh({WDIR, "/vis_attn_wk.mem"}, wk_mem);
            $readmemh({WDIR, "/vis_attn_bk.mem"}, bk_mem);
            $readmemh({WDIR, "/vis_attn_wv.mem"}, wv_mem);
            $readmemh({WDIR, "/vis_attn_bv.mem"}, bv_mem);
            $readmemh({WDIR, "/vis_mlp_w1.mem"},  mlp1w);
            $readmemh({WDIR, "/vis_mlp_b1.mem"},  mlp1b);
            $readmemh({WDIR, "/vis_mlp_w2.mem"},  mlp2w);
            $readmemh({WDIR, "/vis_mlp_b2.mem"},  mlp2b);
        end
    end

    // Persistent LIF membrane RAMs (BRAM-mapped for 1024 entries each)
    (* ram_style = "block" *) logic signed [23:0] u_q    [0:TOK_CH-1];
    (* ram_style = "block" *) logic signed [23:0] u_k    [0:TOK_CH-1];
    (* ram_style = "block" *) logic signed [23:0] u_v    [0:TOK_CH-1];
    (* ram_style = "block" *) logic signed [23:0] u_res1 [0:TOK_CH-1];
    (* ram_style = "block" *) logic signed [23:0] u_m1   [0:TOK_CH-1];
    (* ram_style = "block" *) logic signed [23:0] u_res2 [0:TOK_CH-1];

    // Patch Embedding submodule
    logic pe_start, pe_clear, pe_ovf, pe_busy, pe_done;
    logic [4:0] t_idx, t_eff_reg, phase_reg;
    logic       rd_mode_reg;
    logic [15:0] leak_reg;
    logic signed [23:0] vth_reg;
    logic [TOK_CH-1:0]    z_spk_flat;
    logic [10:0]          nc_rd_addr;
    logic signed [23:0]   z_curr_rd_data;

    spiking_patch_embedding #(
        .IMG_H   (IMG_H),
        .IMG_W   (IMG_W),
        .IMG_C   (IMG_C),
        .PATCH_P (PATCH_P),
        .VIS_CH  (VIS_CH),
        .W_FILE  ({WDIR, "/vis_patch_w.mem"}),
        .B_FILE  ({WDIR, "/vis_patch_b.mem"}),
        .P_FILE  ({WDIR, "/vis_pos_enc.mem"})
    ) u_patch_embed (
        .clk             (clk),
        .rst             (rst),
        .start_step      (pe_start),
        .clear_membranes (pe_clear),
        .t_step          (t_idx),
        .t_total         (t_eff_reg),
        .phase           (phase_reg),
        .leak_factor     (leak_reg),
        .threshold       (vth_reg),
        .img_rd_addr     (img_rd_addr),
        .img_rd_data     (img_rd_data),
        .w_we            (1'b0),
        .w_sel           (2'd0),
        .w_addr          (11'd0),
        .w_data          (16'sd0),
        .z_curr_rd_addr  (nc_rd_addr),
        .z_curr_rd_data  (z_curr_rd_data),
        .z_spk_flat      (z_spk_flat),
        .overflow_flag   (pe_ovf),
        .busy            (pe_busy),
        .done            (pe_done)
    );

    // Non-causal Binary Spike Attention (64 tokens, 16 ch) with BRAM read port
    logic [TOK_CH-1:0]    q_flat, k_flat, v_flat;
    logic [15:0]          attn_rd_data;
    logic attn_start, attn_busy, attn_done;

    spiking_attention #(
        .MAX_TOKENS (N_PATCHES),
        .D_MODEL    (VIS_CH)
    ) u_vis_attn (
        .clk            (clk),
        .rst            (rst),
        .start          (attn_start),
        .n_tokens       (N_PATCHES[7:0]),
        .causal_en      (1'b0),
        .num_heads      (3'd1),
        .q_flat         (q_flat),
        .k_flat         (k_flat),
        .v_flat         (v_flat),
        .out_rd_addr    (nc_rd_addr),
        .out_rd_data    (attn_rd_data),
        .out_q4_12_flat (),
        .busy           (attn_busy),
        .done           (attn_done)
    );

    // Visual Projector (2-Layer LIF MLP: 16 -> 16 -> 8)
    logic proj_start, proj_ovf, proj_busy, proj_done;
    logic [VIS_CH*16-1:0] global_r_reg;
    logic [LATENT_DIM*8-1:0] proj_cnt_unused;

    spiking_mlp #(
        .IN_DIM      (VIS_CH),
        .HIDDEN_DIM  (VIS_CH),
        .OUT_DIM     (LATENT_DIM),
        .IN_IS_SPIKE (0),
        .W1_FILE     ({WDIR, "/vis_proj_w1.mem"}),
        .B1_FILE     ({WDIR, "/vis_proj_b1.mem"}),
        .W2_FILE     ({WDIR, "/vis_proj_w2.mem"}),
        .B2_FILE     ({WDIR, "/vis_proj_b2.mem"})
    ) u_vis_proj (
        .clk            (clk),
        .rst            (rst),
        .start          (proj_start),
        .clear_before   (1'b1),
        .t_steps        (t_eff_reg),
        .readout_mode   (rd_mode_reg),
        .leak_factor    (leak_reg),
        .threshold      (vth_reg),
        .x_in_flat      (global_r_reg),
        .w_we           (1'b0),
        .w_sel          (2'd0),
        .w_addr         (12'd0),
        .w_data         (16'sd0),
        .y_out_flat     (visual_latent_flat),
        .spike_cnt_flat (proj_cnt_unused),
        .overflow_flag  (proj_ovf),
        .busy           (proj_busy),
        .done           (proj_done)
    );

    assign global_readout_flat = global_r_reg;

    typedef enum logic [3:0] {
        S_IDLE      = 4'd0,
        S_CLEAR_U   = 4'd1,
        S_PATCH     = 4'd2,
        S_QKV_MAC   = 4'd3,
        S_QKV_LIF   = 4'd4,
        S_ATTN      = 4'd5,
        S_RES1      = 4'd6,
        S_M1_MAC    = 4'd7,
        S_M1_LIF    = 4'd8,
        S_M2_MAC    = 4'd9,
        S_RES2_LIF  = 4'd10,
        S_GLOBAL    = 4'd11,
        S_PROJ_WAIT = 4'd12,
        S_DONE      = 4'd13
    } state_t;

    state_t state;
    logic [10:0] clr_idx;
    logic [6:0]  n_idx;
    logic [4:0]  c_idx, i_idx;
    logic [1:0]  qkv_sel;
    logic signed [39:0] acc;
    logic [VIS_CH-1:0]  r1_spk_buf, h_spk_buf;
    logic [15:0]        global_cnt [0:VIS_CH-1];
    logic               ovf_acc;
    integer k;

    // Combinational MAC & LIF engine
    logic signed [15:0] mac_w;
    logic               mac_spk;
    logic signed [39:0] mac_term;
    logic [24:0]        acc_p, res_p, dec_p, pre_p, sub_p;
    logic signed [23:0] lif_u_cur, lif_curr_in, lif_u_next;
    logic               lif_spk, lif_ovf;
    logic signed [15:0] attn_val_nc;
    logic signed [23:0] attn_q8_nc;
    logic signed [23:0] skip_curr_nc;
    logic [27:0]        glob_num, glob_quot;
    logic [15:0]        glob_den;
    logic [16:0]        glob_q4_12;

    always @(*) begin
        mac_w   = 16'sd0;
        mac_spk = 1'b0;
        case (state)
            S_QKV_MAC: begin
                if (qkv_sel == 2'd0)      mac_w = wq_mem[c_idx * VIS_CH + i_idx];
                else if (qkv_sel == 2'd1) mac_w = wk_mem[c_idx * VIS_CH + i_idx];
                else                      mac_w = wv_mem[c_idx * VIS_CH + i_idx];
                mac_spk = z_spk_flat[n_idx * VIS_CH + i_idx];
            end
            S_M1_MAC: begin
                mac_w   = mlp1w[c_idx * VIS_CH + i_idx];
                mac_spk = r1_spk_buf[i_idx];
            end
            S_M2_MAC: begin
                mac_w   = mlp2w[c_idx * VIS_CH + i_idx];
                mac_spk = h_spk_buf[i_idx];
            end
            default: ;
        endcase
        mac_term = mac_spk ? ({{24{mac_w[15]}}, mac_w} <<< 12) : 40'sd0;

        nc_rd_addr   = n_idx * VIS_CH + c_idx;
        acc_p        = acc_to_q8_16_fn(acc);
        attn_val_nc  = $signed(attn_rd_data);
        attn_q8_nc   = q4_12_to_q8_16(attn_val_nc);
        skip_curr_nc = z_curr_rd_data;

        lif_u_cur   = 24'sd0;
        lif_curr_in = 24'sd0;
        res_p       = 25'd0;
        case (state)
            S_QKV_LIF: begin
                if (qkv_sel == 2'd0)      lif_u_cur = u_q[n_idx * VIS_CH + c_idx];
                else if (qkv_sel == 2'd1) lif_u_cur = u_k[n_idx * VIS_CH + c_idx];
                else                      lif_u_cur = u_v[n_idx * VIS_CH + c_idx];
                lif_curr_in = acc_p[23:0];
            end
            S_RES1: begin
                lif_u_cur   = u_res1[n_idx * VIS_CH + c_idx];
                res_p       = sat_q8_16_bounds(
                    {{24{attn_q8_nc[23]}}, attn_q8_nc} +
                    {{24{skip_curr_nc[23]}}, skip_curr_nc},
                    Q8_16_MIN, Q8_16_MAX
                );
                lif_curr_in = res_p[23:0];
            end
            S_M1_LIF: begin
                lif_u_cur   = u_m1[n_idx * VIS_CH + c_idx];
                lif_curr_in = acc_p[23:0];
            end
            S_RES2_LIF: begin
                lif_u_cur   = u_res2[n_idx * VIS_CH + c_idx];
                res_p       = sat_q8_16_bounds(
                    {{24{acc_p[23]}}, acc_p[23:0]} +
                    {{24{attn_q8_nc[23]}}, attn_q8_nc},
                    Q8_16_MIN, Q8_16_MAX
                );
                lif_curr_in = res_p[23:0];
            end
            default: ;
        endcase

        dec_p      = mul_q8_16_uq0_16_fn(lif_u_cur, leak_reg);
        pre_p      = sat_q8_16_bounds({{24{dec_p[23]}}, dec_p[23:0]} + {{24{lif_curr_in[23]}}, lif_curr_in}, Q8_16_MIN, Q8_16_MAX);
        lif_spk    = ($signed(pre_p[23:0]) >= vth_reg);
        sub_p      = sat_q8_16_bounds({{24{pre_p[23]}}, pre_p[23:0]} - {{24{vth_reg[23]}}, vth_reg}, Q8_16_MIN, Q8_16_MAX);
        lif_u_next = lif_spk ? sub_p[23:0] : pre_p[23:0];
        lif_ovf    = acc_p[24] | res_p[24] | dec_p[24] | pre_p[24] | (lif_spk & sub_p[24]);

        glob_den   = {11'd0, t_eff_reg} * N_PATCHES[15:0];
        glob_num   = {global_cnt[c_idx], 12'd0};
        glob_quot  = glob_num / ((glob_den == 16'd0) ? 28'd1 : {12'd0, glob_den});
        glob_q4_12 = sat_q4_12_with_flag({20'd0, glob_quot});
    end

    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; done <= 1'b0; overflow_flag <= 1'b0;
            pe_start <= 1'b0; pe_clear <= 1'b0; attn_start <= 1'b0; proj_start <= 1'b0;
            t_idx <= 5'd0; t_eff_reg <= 5'd4; phase_reg <= 5'd0; rd_mode_reg <= 1'b0;
            leak_reg <= 16'd57344; vth_reg <= 24'sd32768;
            clr_idx <= 11'd0; n_idx <= 7'd0; c_idx <= 5'd0; i_idx <= 5'd0; qkv_sel <= 2'd0;
            acc <= 40'sd0; r1_spk_buf <= '0; h_spk_buf <= '0;
            q_flat <= '0; k_flat <= '0; v_flat <= '0; global_r_reg <= '0; ovf_acc <= 1'b0;
            for (k = 0; k < VIS_CH; k = k + 1) global_cnt[k] <= 16'd0;
        end else begin
            done       <= 1'b0;
            pe_start   <= 1'b0;
            attn_start <= 1'b0;
            proj_start <= 1'b0;

            case (state)
                S_IDLE: if (start) begin
                    t_eff_reg     <= (t_steps == 5'd0) ? 5'd1 : t_steps;
                    phase_reg     <= phase;
                    rd_mode_reg   <= readout_mode;
                    leak_reg      <= leak_factor;
                    vth_reg       <= threshold;
                    t_idx         <= 5'd0;
                    clr_idx       <= 11'd0;
                    ovf_acc       <= 1'b0;
                    overflow_flag <= 1'b0;
                    for (k = 0; k < VIS_CH; k = k + 1) global_cnt[k] <= 16'd0;
                    state         <= S_CLEAR_U;
                end

                S_CLEAR_U: begin
                    u_q[clr_idx]    <= 24'sd0;
                    u_k[clr_idx]    <= 24'sd0;
                    u_v[clr_idx]    <= 24'sd0;
                    u_res1[clr_idx] <= 24'sd0;
                    u_m1[clr_idx]   <= 24'sd0;
                    u_res2[clr_idx] <= 24'sd0;
                    if (clr_idx == TOK_CH - 1) begin
                        pe_clear <= 1'b1;
                        pe_start <= 1'b1;
                        state    <= S_PATCH;
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                    end
                end

                S_PATCH: begin
                    if (pe_done) begin
                        ovf_acc <= ovf_acc | pe_ovf;
                        n_idx   <= 7'd0;
                        c_idx   <= 5'd0;
                        i_idx   <= 5'd0;
                        qkv_sel <= 2'd0;
                        acc     <= bias_q4_12_to_acc(bq_mem[0]);
                        state   <= S_QKV_MAC;
                    end
                end

                S_QKV_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == VIS_CH - 1) begin i_idx <= 5'd0; state <= S_QKV_LIF; end
                    else i_idx <= i_idx + 5'd1;
                end

                S_QKV_LIF: begin
                    ovf_acc <= ovf_acc | lif_ovf;
                    if (qkv_sel == 2'd0) begin
                        u_q[n_idx * VIS_CH + c_idx]    <= lif_u_next;
                        q_flat[n_idx * VIS_CH + c_idx] <= lif_spk;
                    end else if (qkv_sel == 2'd1) begin
                        u_k[n_idx * VIS_CH + c_idx]    <= lif_u_next;
                        k_flat[n_idx * VIS_CH + c_idx] <= lif_spk;
                    end else begin
                        u_v[n_idx * VIS_CH + c_idx]    <= lif_u_next;
                        v_flat[n_idx * VIS_CH + c_idx] <= lif_spk;
                    end

                    if (c_idx == VIS_CH - 1) begin
                        c_idx <= 5'd0; i_idx <= 5'd0;
                        if (qkv_sel == 2'd0) begin
                            qkv_sel <= 2'd1; acc <= bias_q4_12_to_acc(bk_mem[0]); state <= S_QKV_MAC;
                        end else if (qkv_sel == 2'd1) begin
                            qkv_sel <= 2'd2; acc <= bias_q4_12_to_acc(bv_mem[0]); state <= S_QKV_MAC;
                        end else begin
                            qkv_sel <= 2'd0;
                            if (n_idx == N_PATCHES - 1) begin
                                attn_start <= 1'b1;
                                state      <= S_ATTN;
                            end else begin
                                n_idx <= n_idx + 7'd1;
                                acc   <= bias_q4_12_to_acc(bq_mem[0]);
                                state <= S_QKV_MAC;
                            end
                        end
                    end else begin
                        c_idx <= c_idx + 5'd1; i_idx <= 5'd0;
                        if (qkv_sel == 2'd0)      acc <= bias_q4_12_to_acc(bq_mem[c_idx + 1]);
                        else if (qkv_sel == 2'd1) acc <= bias_q4_12_to_acc(bk_mem[c_idx + 1]);
                        else                      acc <= bias_q4_12_to_acc(bv_mem[c_idx + 1]);
                        state <= S_QKV_MAC;
                    end
                end

                S_ATTN: begin
                    if (attn_done) begin
                        n_idx <= 7'd0;
                        c_idx <= 5'd0;
                        state <= S_RES1;
                    end
                end

                S_RES1: begin
                    u_res1[n_idx * VIS_CH + c_idx] <= lif_u_next;
                    r1_spk_buf[c_idx]              <= lif_spk;
                    ovf_acc                        <= ovf_acc | lif_ovf;
                    if (c_idx == VIS_CH - 1) begin
                        c_idx <= 5'd0; i_idx <= 5'd0;
                        acc   <= bias_q4_12_to_acc(mlp1b[0]);
                        state <= S_M1_MAC;
                    end else begin
                        c_idx <= c_idx + 5'd1;
                    end
                end

                S_M1_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == VIS_CH - 1) begin i_idx <= 5'd0; state <= S_M1_LIF; end
                    else i_idx <= i_idx + 5'd1;
                end

                S_M1_LIF: begin
                    u_m1[n_idx * VIS_CH + c_idx] <= lif_u_next;
                    h_spk_buf[c_idx]             <= lif_spk;
                    ovf_acc                      <= ovf_acc | lif_ovf;
                    if (c_idx == VIS_CH - 1) begin
                        c_idx <= 5'd0; i_idx <= 5'd0;
                        acc   <= bias_q4_12_to_acc(mlp2b[0]);
                        state <= S_M2_MAC;
                    end else begin
                        c_idx <= c_idx + 5'd1; i_idx <= 5'd0;
                        acc   <= bias_q4_12_to_acc(mlp1b[c_idx + 1]);
                        state <= S_M1_MAC;
                    end
                end

                S_M2_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == VIS_CH - 1) begin i_idx <= 5'd0; state <= S_RES2_LIF; end
                    else i_idx <= i_idx + 5'd1;
                end

                S_RES2_LIF: begin
                    u_res2[n_idx * VIS_CH + c_idx] <= lif_u_next;
                    if (lif_spk) global_cnt[c_idx] <= global_cnt[c_idx] + 16'd1;
                    ovf_acc <= ovf_acc | lif_ovf;
                    if (c_idx == VIS_CH - 1) begin
                        if (n_idx == N_PATCHES - 1) begin
                            if (t_idx == t_eff_reg - 5'd1) begin
                                c_idx <= 5'd0;
                                state <= S_GLOBAL;
                            end else begin
                                t_idx    <= t_idx + 5'd1;
                                pe_clear <= 1'b0;
                                pe_start <= 1'b1;
                                state    <= S_PATCH;
                            end
                        end else begin
                            n_idx <= n_idx + 7'd1;
                            c_idx <= 5'd0;
                            state <= S_RES1;
                        end
                    end else begin
                        c_idx <= c_idx + 5'd1; i_idx <= 5'd0;
                        acc   <= bias_q4_12_to_acc(mlp2b[c_idx + 1]);
                        state <= S_M2_MAC;
                    end
                end

                S_GLOBAL: begin
                    global_r_reg[c_idx*16 +: 16] <= glob_q4_12[15:0];
                    ovf_acc                      <= ovf_acc | glob_q4_12[16];
                    if (c_idx == VIS_CH - 1) begin
                        proj_start <= 1'b1;
                        state      <= S_PROJ_WAIT;
                    end else begin
                        c_idx <= c_idx + 5'd1;
                    end
                end

                S_PROJ_WAIT: begin
                    if (proj_done) begin
                        overflow_flag <= ovf_acc | proj_ovf;
                        state         <= S_DONE;
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
