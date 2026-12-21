// =============================================================================
// spiking_predictor.sv
// Hierarchical Causal Spike-Driven Transformer Predictor (Section 13).
//
// Pipeline per simulation step t = 0..T-1:
//   1. Input projection (z_t * W_in + b_in) + Positional Encoding P_t -> LIF
//   2. Spiking Q, K, V projections (pure LUT spike MAC + LIF)
//   3. Causal Binary Spike-Driven Attention (via spiking_attention.sv)
//   4. Spike-driven Current-Domain Residual + Action-Conditioned Current Modulation + LIF
//   5. Two-layer LIF FFN (D_MODEL -> D_FF -> D_MODEL)
//   6. Output projection (D_MODEL -> OUT_DIM) + LIF + Configurable Readout (Rate/Membrane)
//
// Separate parameter sets per hierarchy level via .mem file parameters + runtime
// weight-loading port. Exact bit-for-bit match with reference/spiking_predictor.py.
// =============================================================================

module spiking_predictor #(
    parameter int MAX_CTX     = 4,
    parameter int LATENT_DIM  = 8,
    parameter int ACT_DIM     = 8,
    parameter int D_MODEL     = 8,
    parameter int D_FF        = 16,
    parameter PREFIX   = "parameters/mock_weights/pred_l1"
) (
    input  logic                                  clk,
    input  logic                                  rst,
    input  logic                                  start,
    input  logic [3:0]                            n_tokens,       // 1..MAX_CTX
    input  logic [4:0]                            t_steps,        // 1..16
    input  logic                                  readout_mode,   // 0: rate, 1: membrane
    input  logic                                  action_mod_en,
    input  logic [2:0]                            num_heads,      // 1, 2, 4
    input  logic [15:0]                           leak_factor,
    input  logic signed [23:0]                    threshold,
    input  logic [MAX_CTX*LATENT_DIM*16-1:0]      z_ctx_flat,
    input  logic [MAX_CTX*ACT_DIM*16-1:0]         a_ctx_flat,

    // Runtime parameter write port
    input  logic                                  w_we,
    input  logic [4:0]                            w_sel,
    input  logic [9:0]                            w_addr,
    input  logic signed [15:0]                    w_data,

    output logic [LATENT_DIM*16-1:0]              pred_latent_flat,
    output logic [LATENT_DIM*8-1:0]               spike_cnt_flat,
    output logic                                  overflow_flag,
    output logic                                  busy,
    output logic                                  done
);
    import fixed_point_pkg::*;

    // Parameter memories (initialized via .mem files, overridable via w_we)
    (* ram_style = "distributed" *) logic signed [15:0] win_mem  [0:D_MODEL*LATENT_DIM-1];
    (* ram_style = "distributed" *) logic signed [15:0] bin_mem  [0:D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] pos_mem  [0:MAX_CTX*D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] wq_mem   [0:D_MODEL*D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] bq_mem   [0:D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] wk_mem   [0:D_MODEL*D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] bk_mem   [0:D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] wv_mem   [0:D_MODEL*D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] bv_mem   [0:D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] wg_mem   [0:D_MODEL*ACT_DIM-1];
    (* ram_style = "distributed" *) logic signed [15:0] bg_mem   [0:D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] ff1w_mem [0:D_FF*D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] ff1b_mem [0:D_FF-1];
    (* ram_style = "distributed" *) logic signed [15:0] ff2w_mem [0:D_MODEL*D_FF-1];
    (* ram_style = "distributed" *) logic signed [15:0] ff2b_mem [0:D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] wout_mem [0:LATENT_DIM*D_MODEL-1];
    (* ram_style = "distributed" *) logic signed [15:0] bout_mem [0:LATENT_DIM-1];

    initial begin
        if (PREFIX != "") begin
            $readmemh({PREFIX, "_win.mem"},   win_mem);
            $readmemh({PREFIX, "_bin.mem"},   bin_mem);
            $readmemh({PREFIX, "_pos.mem"},   pos_mem);
            $readmemh({PREFIX, "_wq.mem"},    wq_mem);
            $readmemh({PREFIX, "_bq.mem"},    bq_mem);
            $readmemh({PREFIX, "_wk.mem"},    wk_mem);
            $readmemh({PREFIX, "_bk.mem"},    bk_mem);
            $readmemh({PREFIX, "_wv.mem"},    wv_mem);
            $readmemh({PREFIX, "_bv.mem"},    bv_mem);
            $readmemh({PREFIX, "_wg.mem"},    wg_mem);
            $readmemh({PREFIX, "_bg.mem"},    bg_mem);
            $readmemh({PREFIX, "_ff_w1.mem"}, ff1w_mem);
            $readmemh({PREFIX, "_ff_b1.mem"}, ff1b_mem);
            $readmemh({PREFIX, "_ff_w2.mem"}, ff2w_mem);
            $readmemh({PREFIX, "_ff_b2.mem"}, ff2b_mem);
            $readmemh({PREFIX, "_wout.mem"},  wout_mem);
            $readmemh({PREFIX, "_bout.mem"},  bout_mem);
        end
    end

    // Latched inputs & precomputed time-invariant currents
    logic signed [15:0] z_buf       [0:MAX_CTX*LATENT_DIM-1];
    logic signed [15:0] a_buf       [0:MAX_CTX*ACT_DIM-1];
    logic signed [23:0] in_curr_pos [0:MAX_CTX*D_MODEL-1];
    logic signed [23:0] act_curr    [0:D_MODEL-1];

    // Persistent LIF membrane potentials across t = 0..T-1
    logic signed [23:0] u_in  [0:MAX_CTX*D_MODEL-1];
    logic signed [23:0] u_q   [0:MAX_CTX*D_MODEL-1];
    logic signed [23:0] u_k   [0:MAX_CTX*D_MODEL-1];
    logic signed [23:0] u_v   [0:MAX_CTX*D_MODEL-1];
    logic signed [23:0] u_mod [0:D_MODEL-1];
    logic signed [23:0] u_ff1 [0:D_FF-1];
    logic signed [23:0] u_ff2 [0:D_MODEL-1];
    logic signed [23:0] u_out [0:LATENT_DIM-1];

    // Binary spike buffers
    logic [D_MODEL-1:0] x0_spk;
    logic [MAX_CTX*D_MODEL-1:0] q_flat, k_flat, v_flat;
    logic [D_MODEL-1:0] xmod_spk;
    logic [D_FF-1:0]    hff_spk;
    logic [D_MODEL-1:0] yff_spk;
    logic [7:0]         out_cnt [0:LATENT_DIM-1];
    logic signed [15:0] out_buf [0:LATENT_DIM-1];

    // Causal binary spike attention submodule
    logic attn_start, attn_busy, attn_done;
    logic [MAX_CTX*D_MODEL*16-1:0] attn_out_flat;
    logic [3:0]  n_tok_reg;
    logic [2:0]  heads_reg;

    spiking_attention #(
        .MAX_TOKENS (MAX_CTX),
        .D_MODEL    (D_MODEL)
    ) u_causal_attn (
        .clk            (clk),
        .rst            (rst),
        .start          (attn_start),
        .n_tokens       ({4'd0, n_tok_reg}),
        .causal_en      (1'b1),
        .num_heads      (heads_reg),
        .q_flat         (q_flat),
        .k_flat         (k_flat),
        .v_flat         (v_flat),
        .out_rd_addr    (11'd0),
        .out_rd_data    (),
        .out_q4_12_flat (attn_out_flat),
        .busy           (attn_busy),
        .done           (attn_done)
    );

    typedef enum logic [3:0] {
        S_IDLE      = 4'd0,
        S_PRE_IN    = 4'd1,
        S_PRE_ACT   = 4'd2,
        S_STEP_IN   = 4'd3,
        S_QKV_MAC   = 4'd4,
        S_QKV_LIF   = 4'd5,
        S_ATTN_WAIT = 4'd6,
        S_RES_MOD   = 4'd7,
        S_FF1_MAC   = 4'd8,
        S_FF1_LIF   = 4'd9,
        S_FF2_MAC   = 4'd10,
        S_FF2_LIF   = 4'd11,
        S_OUT_MAC   = 4'd12,
        S_OUT_LIF   = 4'd13,
        S_READOUT   = 4'd14,
        S_DONE      = 4'd15
    } state_t;

    state_t state;
    logic [4:0]         t_idx, t_eff_reg;
    logic               rd_mode_reg, act_en_reg;
    logic [15:0]        leak_reg;
    logic signed [23:0] vth_reg;
    integer tok_idx, j_idx, i_idx, qkv_sel, k;
    logic signed [39:0] acc;
    logic               ovf_acc;

    // Shared combinational LIF helper
    logic signed [23:0] lif_u_in, lif_curr;
    logic [24:0]        lif_dec, lif_pre, lif_sub;
    logic               lif_spk, lif_ovf;
    logic signed [23:0] lif_u_next;

    // Action modulation helper
    logic signed [23:0] res_sum_c, mod_curr_c;
    logic               res_ovf_c, mod_ovf_c;
    logic [24:0]        acc_curr_p, in_pos_p;
    logic signed [15:0] last_attn_val;
    logic signed [23:0] pos_q8, last_attn_q8, in_last_q8;
    logic [24:0]        res_sum_p;

    always @(*) begin
        acc_curr_p = acc_to_q8_16_fn(acc);
        pos_q8     = q4_12_to_q8_16(pos_mem[tok_idx*D_MODEL + j_idx]);
        in_pos_p   = sat_q8_16_bounds(
            {{24{acc_curr_p[23]}}, acc_curr_p[23:0]} + {{24{pos_q8[23]}}, pos_q8},
            Q8_16_MIN, Q8_16_MAX
        );

        last_attn_val = $signed(attn_out_flat[((n_tok_reg - 4'd1)*D_MODEL + j_idx)*16 +: 16]);
        last_attn_q8  = q4_12_to_q8_16(last_attn_val);
        in_last_q8    = in_curr_pos[(n_tok_reg - 4'd1)*D_MODEL + j_idx];
        res_sum_p = sat_q8_16_bounds(
            {{24{last_attn_q8[23]}}, last_attn_q8} +
            {{24{in_last_q8[23]}}, in_last_q8},
            Q8_16_MIN, Q8_16_MAX
        );
        res_sum_c = res_sum_p[23:0];
        res_ovf_c = res_sum_p[24];
    end

    action_modulation u_act_mod (
        .mod_enable  (act_en_reg),
        .i_attention (res_sum_c),
        .g_action    (act_curr[j_idx]),
        .i_mod_out   (mod_curr_c),
        .overflow    (mod_ovf_c)
    );

    always @(*) begin
        lif_u_in = 24'sd0;
        lif_curr = 24'sd0;
        case (state)
            S_STEP_IN: begin
                lif_u_in = u_in[tok_idx*D_MODEL + j_idx];
                lif_curr = in_curr_pos[tok_idx*D_MODEL + j_idx];
            end
            S_QKV_LIF: begin
                lif_curr = acc_curr_p[23:0];
                if (qkv_sel == 0)      lif_u_in = u_q[tok_idx*D_MODEL + j_idx];
                else if (qkv_sel == 1) lif_u_in = u_k[tok_idx*D_MODEL + j_idx];
                else                   lif_u_in = u_v[tok_idx*D_MODEL + j_idx];
            end
            S_RES_MOD: begin
                lif_u_in = u_mod[j_idx];
                lif_curr = mod_curr_c;
            end
            S_FF1_LIF: begin
                lif_u_in = u_ff1[j_idx];
                lif_curr = acc_curr_p[23:0];
            end
            S_FF2_LIF: begin
                lif_u_in = u_ff2[j_idx];
                lif_curr = acc_curr_p[23:0];
            end
            S_OUT_LIF: begin
                lif_u_in = u_out[j_idx];
                lif_curr = acc_curr_p[23:0];
            end
            default: begin
                lif_u_in = 24'sd0;
                lif_curr = 24'sd0;
            end
        endcase

        lif_dec    = mul_q8_16_uq0_16_fn(lif_u_in, leak_reg);
        lif_pre    = sat_q8_16_bounds({{24{lif_dec[23]}}, lif_dec[23:0]} + {{24{lif_curr[23]}}, lif_curr}, Q8_16_MIN, Q8_16_MAX);
        lif_spk    = ($signed(lif_pre[23:0]) >= vth_reg);
        lif_sub    = sat_q8_16_bounds({{24{lif_pre[23]}}, lif_pre[23:0]} - {{24{vth_reg[23]}}, vth_reg}, Q8_16_MIN, Q8_16_MAX);
        lif_u_next = lif_spk ? lif_sub[23:0] : lif_pre[23:0];
        lif_ovf    = lif_dec[24] | lif_pre[24] | (lif_spk & lif_sub[24]);
    end

    // Shared MAC combinational term
    logic signed [15:0] mac_x, mac_w;
    logic signed [39:0] mac_term;
    logic [23:0] rate_num, rate_quot;
    logic [16:0] rd_pack;

    always @(*) begin
        mac_x    = 16'sd0;
        mac_w    = 16'sd0;
        mac_term = 40'sd0;
        case (state)
            S_PRE_IN: begin
                mac_x    = z_buf[tok_idx*LATENT_DIM + i_idx];
                mac_w    = win_mem[j_idx*LATENT_DIM + i_idx];
                mac_term = {{24{mac_x[15]}}, mac_x} * {{24{mac_w[15]}}, mac_w};
            end
            S_PRE_ACT: begin
                mac_x    = a_buf[(n_tok_reg - 4'd1)*ACT_DIM + i_idx];
                mac_w    = wg_mem[j_idx*ACT_DIM + i_idx];
                mac_term = {{24{mac_x[15]}}, mac_x} * {{24{mac_w[15]}}, mac_w};
            end
            S_QKV_MAC: begin
                if (qkv_sel == 0)      mac_w = wq_mem[j_idx*D_MODEL + i_idx];
                else if (qkv_sel == 1) mac_w = wk_mem[j_idx*D_MODEL + i_idx];
                else                   mac_w = wv_mem[j_idx*D_MODEL + i_idx];
                mac_term = x0_spk[i_idx] ? ({{24{mac_w[15]}}, mac_w} <<< 12) : 40'sd0;
            end
            S_FF1_MAC: begin
                mac_w    = ff1w_mem[j_idx*D_MODEL + i_idx];
                mac_term = xmod_spk[i_idx] ? ({{24{mac_w[15]}}, mac_w} <<< 12) : 40'sd0;
            end
            S_FF2_MAC: begin
                mac_w    = ff2w_mem[j_idx*D_FF + i_idx];
                mac_term = hff_spk[i_idx] ? ({{24{mac_w[15]}}, mac_w} <<< 12) : 40'sd0;
            end
            S_OUT_MAC: begin
                mac_w    = wout_mem[j_idx*D_MODEL + i_idx];
                mac_term = yff_spk[i_idx] ? ({{24{mac_w[15]}}, mac_w} <<< 12) : 40'sd0;
            end
            default: mac_term = 40'sd0;
        endcase

        rate_num  = {4'd0, out_cnt[j_idx], 12'd0};
        rate_quot = rate_num / {19'd0, t_eff_reg};
        if (rd_mode_reg == 1'b0)
            rd_pack = sat_q4_12_with_flag({24'd0, rate_quot});
        else
            rd_pack = q8_16_to_q4_12_with_flag(u_out[j_idx]);
    end

    genvar g;
    generate
        for (g = 0; g < LATENT_DIM; g = g + 1) begin : gen_out
            assign pred_latent_flat[g*16 +: 16] = out_buf[g];
            assign spike_cnt_flat[g*8 +: 8]     = out_cnt[g];
        end
    endgenerate

    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        // Runtime parameter load support
        if (w_we) begin
            case (w_sel)
                5'd0:  if (w_addr < D_MODEL*LATENT_DIM) win_mem[w_addr]  <= w_data;
                5'd1:  if (w_addr < D_MODEL)            bin_mem[w_addr]  <= w_data;
                5'd2:  if (w_addr < MAX_CTX*D_MODEL)    pos_mem[w_addr]  <= w_data;
                5'd3:  if (w_addr < D_MODEL*D_MODEL)    wq_mem[w_addr]   <= w_data;
                5'd4:  if (w_addr < D_MODEL)            bq_mem[w_addr]   <= w_data;
                5'd5:  if (w_addr < D_MODEL*D_MODEL)    wk_mem[w_addr]   <= w_data;
                5'd6:  if (w_addr < D_MODEL)            bk_mem[w_addr]   <= w_data;
                5'd7:  if (w_addr < D_MODEL*D_MODEL)    wv_mem[w_addr]   <= w_data;
                5'd8:  if (w_addr < D_MODEL)            bv_mem[w_addr]   <= w_data;
                5'd9:  if (w_addr < D_MODEL*ACT_DIM)    wg_mem[w_addr]   <= w_data;
                5'd10: if (w_addr < D_MODEL)            bg_mem[w_addr]   <= w_data;
                5'd11: if (w_addr < D_FF*D_MODEL)       ff1w_mem[w_addr] <= w_data;
                5'd12: if (w_addr < D_FF)               ff1b_mem[w_addr] <= w_data;
                5'd13: if (w_addr < D_MODEL*D_FF)       ff2w_mem[w_addr] <= w_data;
                5'd14: if (w_addr < D_MODEL)            ff2b_mem[w_addr] <= w_data;
                5'd15: if (w_addr < LATENT_DIM*D_MODEL) wout_mem[w_addr] <= w_data;
                5'd16: if (w_addr < LATENT_DIM)         bout_mem[w_addr] <= w_data;
                default: ;
            endcase
        end

        if (rst) begin
            state <= S_IDLE; done <= 1'b0; attn_start <= 1'b0; overflow_flag <= 1'b0;
            acc <= 40'sd0; ovf_acc <= 1'b0; n_tok_reg <= 4'd1; t_eff_reg <= 5'd4; t_idx <= 5'd0;
            rd_mode_reg <= 1'b0; act_en_reg <= 1'b1; heads_reg <= 3'd1;
            leak_reg <= 16'd57344; vth_reg <= 24'sd32768;
            tok_idx <= 0; j_idx <= 0; i_idx <= 0; qkv_sel <= 0;
            x0_spk <= '0; q_flat <= '0; k_flat <= '0; v_flat <= '0;
            xmod_spk <= '0; hff_spk <= '0; yff_spk <= '0;
            for (k = 0; k < MAX_CTX*LATENT_DIM; k = k + 1) z_buf[k] <= 16'sd0;
            for (k = 0; k < MAX_CTX*ACT_DIM; k = k + 1)    a_buf[k] <= 16'sd0;
            for (k = 0; k < MAX_CTX*D_MODEL; k = k + 1) begin
                in_curr_pos[k] <= 24'sd0; u_in[k] <= 24'sd0; u_q[k] <= 24'sd0; u_k[k] <= 24'sd0; u_v[k] <= 24'sd0;
            end
            for (k = 0; k < D_MODEL; k = k + 1) begin
                act_curr[k] <= 24'sd0; u_mod[k] <= 24'sd0; u_ff2[k] <= 24'sd0;
            end
            for (k = 0; k < D_FF; k = k + 1) u_ff1[k] <= 24'sd0;
            for (k = 0; k < LATENT_DIM; k = k + 1) begin
                u_out[k] <= 24'sd0; out_cnt[k] <= 8'd0; out_buf[k] <= 16'sd0;
            end
        end else begin
            done       <= 1'b0;
            attn_start <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    for (k = 0; k < MAX_CTX*LATENT_DIM; k = k + 1)
                        z_buf[k] <= $signed(z_ctx_flat[k*16 +: 16]);
                    for (k = 0; k < MAX_CTX*ACT_DIM; k = k + 1)
                        a_buf[k] <= $signed(a_ctx_flat[k*16 +: 16]);
                    for (k = 0; k < MAX_CTX*D_MODEL; k = k + 1) begin
                        u_in[k] <= 24'sd0; u_q[k] <= 24'sd0; u_k[k] <= 24'sd0; u_v[k] <= 24'sd0;
                    end
                    for (k = 0; k < D_MODEL; k = k + 1) begin
                        u_mod[k] <= 24'sd0; u_ff2[k] <= 24'sd0; act_curr[k] <= 24'sd0;
                    end
                    for (k = 0; k < D_FF; k = k + 1) u_ff1[k] <= 24'sd0;
                    for (k = 0; k < LATENT_DIM; k = k + 1) begin
                        u_out[k] <= 24'sd0; out_cnt[k] <= 8'd0;
                    end
                    n_tok_reg     <= (n_tokens == 4'd0) ? 4'd1 : n_tokens;
                    t_eff_reg     <= (t_steps == 5'd0)  ? 5'd1 : t_steps;
                    rd_mode_reg   <= readout_mode;
                    act_en_reg    <= action_mod_en;
                    heads_reg     <= num_heads;
                    leak_reg      <= leak_factor;
                    vth_reg       <= threshold;
                    t_idx         <= 5'd0;
                    tok_idx       <= 0;
                    j_idx         <= 0;
                    i_idx         <= 0;
                    acc           <= bias_q4_12_to_acc(bin_mem[0]);
                    ovf_acc       <= 1'b0;
                    overflow_flag <= 1'b0;
                    state         <= S_PRE_IN;
                end

                // Precompute time-invariant input currents + positional encoding for all context tokens
                S_PRE_IN: begin
                    if (i_idx < LATENT_DIM) begin
                        acc   <= acc + mac_term;
                        i_idx <= i_idx + 1;
                    end else begin
                        in_curr_pos[tok_idx*D_MODEL + j_idx] <= in_pos_p[23:0];
                        ovf_acc <= ovf_acc | acc_curr_p[24] | in_pos_p[24];
                        i_idx <= 0;
                        if (j_idx == D_MODEL - 1) begin
                            j_idx <= 0;
                            if (tok_idx == n_tok_reg - 1) begin
                                tok_idx <= 0;
                                acc     <= bias_q4_12_to_acc(bg_mem[0]);
                                state   <= S_PRE_ACT;
                            end else begin
                                tok_idx <= tok_idx + 1;
                                acc     <= bias_q4_12_to_acc(bin_mem[0]);
                            end
                        end else begin
                            j_idx <= j_idx + 1;
                            acc   <= bias_q4_12_to_acc(bin_mem[j_idx + 1]);
                        end
                    end
                end

                // Precompute action modulation current g(a_last) = a_last * W_g + b_g
                S_PRE_ACT: begin
                    if (i_idx < ACT_DIM) begin
                        acc   <= acc + mac_term;
                        i_idx <= i_idx + 1;
                    end else begin
                        act_curr[j_idx] <= acc_curr_p[23:0];
                        ovf_acc <= ovf_acc | acc_curr_p[24];
                        i_idx <= 0;
                        if (j_idx == D_MODEL - 1) begin
                            j_idx   <= 0;
                            tok_idx <= 0;
                            t_idx   <= 5'd0;
                            state   <= S_STEP_IN;
                        end else begin
                            j_idx <= j_idx + 1;
                            acc   <= bias_q4_12_to_acc(bg_mem[j_idx + 1]);
                        end
                    end
                end

                // Step t: Input LIF for token tok_idx -> x0_spk
                S_STEP_IN: begin
                    u_in[tok_idx*D_MODEL + j_idx] <= lif_u_next;
                    x0_spk[j_idx] <= lif_spk;
                    ovf_acc <= ovf_acc | lif_ovf;
                    if (j_idx == D_MODEL - 1) begin
                        j_idx   <= 0;
                        i_idx   <= 0;
                        qkv_sel <= 0;
                        acc     <= bias_q4_12_to_acc(bq_mem[0]);
                        state   <= S_QKV_MAC;
                    end else begin
                        j_idx <= j_idx + 1;
                    end
                end

                S_QKV_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == D_MODEL - 1) begin
                        i_idx <= 0;
                        state <= S_QKV_LIF;
                    end else begin
                        i_idx <= i_idx + 1;
                    end
                end

                S_QKV_LIF: begin
                    ovf_acc <= ovf_acc | acc_curr_p[24] | lif_ovf;
                    if (qkv_sel == 0) begin
                        u_q[tok_idx*D_MODEL + j_idx] <= lif_u_next;
                        q_flat[tok_idx*D_MODEL + j_idx] <= lif_spk;
                    end else if (qkv_sel == 1) begin
                        u_k[tok_idx*D_MODEL + j_idx] <= lif_u_next;
                        k_flat[tok_idx*D_MODEL + j_idx] <= lif_spk;
                    end else begin
                        u_v[tok_idx*D_MODEL + j_idx] <= lif_u_next;
                        v_flat[tok_idx*D_MODEL + j_idx] <= lif_spk;
                    end

                    if (j_idx == D_MODEL - 1) begin
                        j_idx <= 0;
                        i_idx <= 0;
                        if (qkv_sel == 0) begin
                            qkv_sel <= 1;
                            acc     <= bias_q4_12_to_acc(bk_mem[0]);
                            state   <= S_QKV_MAC;
                        end else if (qkv_sel == 1) begin
                            qkv_sel <= 2;
                            acc     <= bias_q4_12_to_acc(bv_mem[0]);
                            state   <= S_QKV_MAC;
                        end else begin
                            qkv_sel <= 0;
                            if (tok_idx == n_tok_reg - 1) begin
                                attn_start <= 1'b1;
                                state      <= S_ATTN_WAIT;
                            end else begin
                                tok_idx <= tok_idx + 1;
                                state   <= S_STEP_IN;
                            end
                        end
                    end else begin
                        j_idx <= j_idx + 1;
                        i_idx <= 0;
                        if (qkv_sel == 0)      acc <= bias_q4_12_to_acc(bq_mem[j_idx + 1]);
                        else if (qkv_sel == 1) acc <= bias_q4_12_to_acc(bk_mem[j_idx + 1]);
                        else                   acc <= bias_q4_12_to_acc(bv_mem[j_idx + 1]);
                        state <= S_QKV_MAC;
                    end
                end

                S_ATTN_WAIT: begin
                    if (attn_done) begin
                        j_idx <= 0;
                        state <= S_RES_MOD;
                    end
                end

                S_RES_MOD: begin
                    u_mod[j_idx]    <= lif_u_next;
                    xmod_spk[j_idx] <= lif_spk;
                    ovf_acc         <= ovf_acc | res_ovf_c | mod_ovf_c | lif_ovf;
                    if (j_idx == D_MODEL - 1) begin
                        j_idx <= 0;
                        i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(ff1b_mem[0]);
                        state <= S_FF1_MAC;
                    end else begin
                        j_idx <= j_idx + 1;
                    end
                end

                S_FF1_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == D_MODEL - 1) begin i_idx <= 0; state <= S_FF1_LIF; end
                    else i_idx <= i_idx + 1;
                end

                S_FF1_LIF: begin
                    u_ff1[j_idx]   <= lif_u_next;
                    hff_spk[j_idx] <= lif_spk;
                    ovf_acc        <= ovf_acc | acc_curr_p[24] | lif_ovf;
                    if (j_idx == D_FF - 1) begin
                        j_idx <= 0; i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(ff2b_mem[0]);
                        state <= S_FF2_MAC;
                    end else begin
                        j_idx <= j_idx + 1; i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(ff1b_mem[j_idx + 1]);
                        state <= S_FF1_MAC;
                    end
                end

                S_FF2_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == D_FF - 1) begin i_idx <= 0; state <= S_FF2_LIF; end
                    else i_idx <= i_idx + 1;
                end

                S_FF2_LIF: begin
                    u_ff2[j_idx]   <= lif_u_next;
                    yff_spk[j_idx] <= lif_spk;
                    ovf_acc        <= ovf_acc | acc_curr_p[24] | lif_ovf;
                    if (j_idx == D_MODEL - 1) begin
                        j_idx <= 0; i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(bout_mem[0]);
                        state <= S_OUT_MAC;
                    end else begin
                        j_idx <= j_idx + 1; i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(ff2b_mem[j_idx + 1]);
                        state <= S_FF2_MAC;
                    end
                end

                S_OUT_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == D_MODEL - 1) begin i_idx <= 0; state <= S_OUT_LIF; end
                    else i_idx <= i_idx + 1;
                end

                S_OUT_LIF: begin
                    u_out[j_idx] <= lif_u_next;
                    if (lif_spk) out_cnt[j_idx] <= out_cnt[j_idx] + 8'd1;
                    ovf_acc <= ovf_acc | acc_curr_p[24] | lif_ovf;
                    if (j_idx == LATENT_DIM - 1) begin
                        if (t_idx == t_eff_reg - 5'd1) begin
                            j_idx <= 0;
                            state <= S_READOUT;
                        end else begin
                            t_idx   <= t_idx + 5'd1;
                            tok_idx <= 0;
                            j_idx   <= 0;
                            state   <= S_STEP_IN;
                        end
                    end else begin
                        j_idx <= j_idx + 1; i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(bout_mem[j_idx + 1]);
                        state <= S_OUT_MAC;
                    end
                end

                S_READOUT: begin
                    out_buf[j_idx] <= rd_pack[15:0];
                    ovf_acc        <= ovf_acc | rd_pack[16];
                    if (j_idx == LATENT_DIM - 1) begin
                        overflow_flag <= ovf_acc | rd_pack[16];
                        state         <= S_DONE;
                    end else begin
                        j_idx <= j_idx + 1;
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
