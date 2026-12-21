// =============================================================================
// macro_action_encoder.sv
// Upper-Level Recurrent ALIF Macro-Action Aggregator (Section 11).
// Processes a sequence of K lower-level action embeddings z_a[0..K-1] over
// T simulation steps each using recurrent ALIF neurons:
//   I_j = sum_i W_in[j,i]*z_a[k,i] + sum_m W_rec[j,m]*s_prev[m] + b[j]
//   (s_j, u_j, b_j) = ALIF(I_j)
// Proposed neuromorphic replacement for H-JEPA's upper-level Transformer
// action encoder (explicitly documented as non-identical).
// Exact bit-for-bit match with reference/action_encoder.py (MacroActionEncoder).
// =============================================================================

module macro_action_encoder #(
    parameter int ACT_DIM     = 8,
    parameter int WINDOW_K    = 2,
    parameter WIN_FILE = "parameters/mock_weights/macro_act_win.mem",
    parameter WREC_FILE= "parameters/mock_weights/macro_act_wrec.mem",
    parameter B_FILE   = "parameters/mock_weights/macro_act_b.mem"
) (
    input  logic                            clk,
    input  logic                            rst,
    input  logic                            start,
    input  logic [4:0]                      t_steps,        // T per action token
    input  logic                            readout_mode,   // 0: rate, 1: membrane
    input  logic [15:0]                     beta_u,
    input  logic [15:0]                     beta_b,
    input  logic signed [23:0]              v_base,
    input  logic signed [15:0]              rho,
    input  logic [WINDOW_K*ACT_DIM*16-1:0]  action_seq_flat,
    input  logic                            w_we,
    input  logic [1:0]                      w_sel,          // 0:W_in, 1:W_rec, 2:b
    input  logic [9:0]                      w_addr,
    input  logic signed [15:0]              w_data,
    output logic [ACT_DIM*16-1:0]           macro_latent_flat,
    output logic [ACT_DIM*8-1:0]            spike_cnt_flat,
    output logic                            overflow_flag,
    output logic                            busy,
    output logic                            done
);
    import fixed_point_pkg::*;

    localparam int W_DEPTH = ACT_DIM * ACT_DIM;

    (* ram_style = "distributed" *) logic signed [15:0] w_in_mem  [0:W_DEPTH-1];
    (* ram_style = "distributed" *) logic signed [15:0] w_rec_mem [0:W_DEPTH-1];
    (* ram_style = "distributed" *) logic signed [15:0] b_mem     [0:ACT_DIM-1];

    initial begin
        if (WIN_FILE  != "") $readmemh(WIN_FILE,  w_in_mem);
        if (WREC_FILE != "") $readmemh(WREC_FILE, w_rec_mem);
        if (B_FILE    != "") $readmemh(B_FILE,    b_mem);
    end

    logic signed [15:0] seq_buf   [0:WINDOW_K*ACT_DIM-1];
    logic signed [23:0] u_mem     [0:ACT_DIM-1];
    logic signed [23:0] b_tr_mem  [0:ACT_DIM-1];
    logic               alif_pspk [0:ACT_DIM-1]; // per-neuron previous spike for ALIF b update
    logic               prev_spk  [0:ACT_DIM-1]; // recurrent spike vector s_prev
    logic               next_spk  [0:ACT_DIM-1];
    logic [7:0]         spk_cnt   [0:ACT_DIM-1];
    logic signed [15:0] out_buf   [0:ACT_DIM-1];

    typedef enum logic [2:0] {
        S_IDLE    = 3'd0,
        S_MAC_IN  = 3'd1,
        S_MAC_REC = 3'd2,
        S_ALIF    = 3'd3,
        S_READOUT = 3'd4,
        S_DONE    = 3'd5
    } state_t;

    state_t state;
    integer k_idx, j_idx, i_idx, m;
    logic [4:0]         t_idx, t_eff_reg;
    logic               rd_mode_reg;
    logic [15:0]        bu_reg, bb_reg;
    logic signed [23:0] v0_reg;
    logic signed [15:0] rho_reg;
    logic signed [39:0] acc;
    logic               ovf_acc;

    // Shared ALIF combinational update matching alif_neuron.sv bit-for-bit
    logic [24:0] curr_p, udec_p, upre_p, bdec_p, bnext_p, rhob_p, vth_p, usub_p;
    logic        alif_spk_c, alif_ovf_c;
    logic signed [23:0] alif_u_next;

    always @(*) begin
        curr_p  = acc_to_q8_16_fn(acc);
        udec_p  = mul_q8_16_uq0_16_fn(u_mem[j_idx], bu_reg);
        upre_p  = sat_q8_16_bounds({{24{udec_p[23]}}, udec_p[23:0]} + {{24{curr_p[23]}}, curr_p[23:0]}, Q8_16_MIN, Q8_16_MAX);
        bdec_p  = mul_q8_16_uq0_16_fn(b_tr_mem[j_idx], bb_reg);
        bnext_p = sat_q8_16_bounds({{24{bdec_p[23]}}, bdec_p[23:0]} + (alif_pspk[j_idx] ? 48'sd65536 : 48'sd0), 24'sd0, Q8_16_MAX);
        rhob_p  = mul_q8_16_q4_12_fn(bnext_p[23:0], rho_reg);
        vth_p   = sat_q8_16_bounds({{24{v0_reg[23]}}, v0_reg} + {{24{rhob_p[23]}}, rhob_p[23:0]}, Q8_16_MIN, Q8_16_MAX);
        alif_spk_c = ($signed(upre_p[23:0]) >= $signed(vth_p[23:0]));
        usub_p  = sat_q8_16_bounds({{24{upre_p[23]}}, upre_p[23:0]} - {{24{vth_p[23]}}, vth_p[23:0]}, Q8_16_MIN, Q8_16_MAX);
        alif_u_next = alif_spk_c ? usub_p[23:0] : upre_p[23:0];
        alif_ovf_c  = curr_p[24] | udec_p[24] | upre_p[24] | bdec_p[24] | bnext_p[24] | rhob_p[24] | vth_p[24] | (alif_spk_c & usub_p[24]);
    end

    logic signed [15:0] cur_x, cur_win, cur_wrec;
    logic signed [39:0] prod_in, prod_rec;
    logic [23:0]        tot_steps, rate_num, rate_quot;
    logic [16:0]        rd_pack;

    always @(*) begin
        cur_x    = seq_buf[k_idx * ACT_DIM + i_idx];
        cur_win  = w_in_mem[j_idx * ACT_DIM + i_idx];
        cur_wrec = w_rec_mem[j_idx * ACT_DIM + i_idx];
        prod_in  = {{24{cur_x[15]}}, cur_x} * {{24{cur_win[15]}}, cur_win};
        prod_rec = prev_spk[i_idx] ? ({{24{cur_wrec[15]}}, cur_wrec} <<< 12) : 40'sd0;

        tot_steps = WINDOW_K * t_eff_reg;
        rate_num  = {4'd0, spk_cnt[j_idx], 12'd0};
        rate_quot = rate_num / ((tot_steps == 24'd0) ? 24'd1 : tot_steps);
        if (rd_mode_reg == 1'b0)
            rd_pack = sat_q4_12_with_flag({24'd0, rate_quot});
        else
            rd_pack = q8_16_to_q4_12_with_flag(u_mem[j_idx]);
    end

    genvar g;
    generate
        for (g = 0; g < ACT_DIM; g = g + 1) begin : gen_out
            assign macro_latent_flat[g*16 +: 16] = out_buf[g];
            assign spike_cnt_flat[g*8 +: 8]      = spk_cnt[g];
        end
    endgenerate

    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (w_we) begin
            case (w_sel)
                2'd0: if (w_addr < W_DEPTH) w_in_mem[w_addr]  <= w_data;
                2'd1: if (w_addr < W_DEPTH) w_rec_mem[w_addr] <= w_data;
                2'd2: if (w_addr < ACT_DIM) b_mem[w_addr]     <= w_data;
                default: ;
            endcase
        end

        if (rst) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            overflow_flag <= 1'b0;
            acc           <= 40'sd0;
            ovf_acc       <= 1'b0;
            k_idx         <= 0;
            t_idx         <= 5'd0;
            j_idx         <= 0;
            i_idx         <= 0;
            t_eff_reg     <= 5'd4;
            rd_mode_reg   <= 1'b0;
            bu_reg        <= 16'd57344;
            bb_reg        <= 16'd57344;
            v0_reg        <= 24'sd32768;
            rho_reg       <= 16'sd1024;
            for (m = 0; m < ACT_DIM; m = m + 1) begin
                u_mem[m]     <= 24'sd0;
                b_tr_mem[m]  <= 24'sd0;
                alif_pspk[m] <= 1'b0;
                prev_spk[m]  <= 1'b0;
                next_spk[m]  <= 1'b0;
                spk_cnt[m]   <= 8'd0;
                out_buf[m]   <= 16'sd0;
            end
            for (m = 0; m < WINDOW_K*ACT_DIM; m = m + 1) seq_buf[m] <= 16'sd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (m = 0; m < WINDOW_K*ACT_DIM; m = m + 1)
                            seq_buf[m] <= $signed(action_seq_flat[m*16 +: 16]);
                        for (m = 0; m < ACT_DIM; m = m + 1) begin
                            u_mem[m]     <= 24'sd0;
                            b_tr_mem[m]  <= 24'sd0;
                            alif_pspk[m] <= 1'b0;
                            prev_spk[m]  <= 1'b0;
                            next_spk[m]  <= 1'b0;
                            spk_cnt[m]   <= 8'd0;
                        end
                        t_eff_reg     <= (t_steps == 5'd0) ? 5'd1 : t_steps;
                        rd_mode_reg   <= readout_mode;
                        bu_reg        <= beta_u;
                        bb_reg        <= beta_b;
                        v0_reg        <= v_base;
                        rho_reg       <= rho;
                        k_idx         <= 0;
                        t_idx         <= 5'd0;
                        j_idx         <= 0;
                        i_idx         <= 0;
                        acc           <= bias_q4_12_to_acc(b_mem[0]);
                        ovf_acc       <= 1'b0;
                        overflow_flag <= 1'b0;
                        state         <= S_MAC_IN;
                    end
                end

                S_MAC_IN: begin
                    acc <= acc + prod_in;
                    if (i_idx == ACT_DIM - 1) begin
                        i_idx <= 0;
                        state <= S_MAC_REC;
                    end else begin
                        i_idx <= i_idx + 1;
                    end
                end

                S_MAC_REC: begin
                    acc <= acc + prod_rec;
                    if (i_idx == ACT_DIM - 1) begin
                        i_idx <= 0;
                        state <= S_ALIF;
                    end else begin
                        i_idx <= i_idx + 1;
                    end
                end

                S_ALIF: begin
                    u_mem[j_idx]     <= alif_u_next;
                    b_tr_mem[j_idx]  <= bnext_p[23:0];
                    alif_pspk[j_idx] <= alif_spk_c;
                    next_spk[j_idx]  <= alif_spk_c;
                    if (alif_spk_c) spk_cnt[j_idx] <= spk_cnt[j_idx] + 8'd1;
                    ovf_acc <= ovf_acc | alif_ovf_c;

                    if (j_idx == ACT_DIM - 1) begin
                        // Commit recurrent spike vector for next simulation step
                        for (m = 0; m < ACT_DIM - 1; m = m + 1) prev_spk[m] <= next_spk[m];
                        prev_spk[ACT_DIM - 1] <= alif_spk_c;

                        if (t_idx == t_eff_reg - 5'd1) begin
                            if (k_idx == WINDOW_K - 1) begin
                                j_idx <= 0;
                                state <= S_READOUT;
                            end else begin
                                k_idx <= k_idx + 1;
                                t_idx <= 5'd0;
                                j_idx <= 0;
                                i_idx <= 0;
                                acc   <= bias_q4_12_to_acc(b_mem[0]);
                                state <= S_MAC_IN;
                            end
                        end else begin
                            t_idx <= t_idx + 5'd1;
                            j_idx <= 0;
                            i_idx <= 0;
                            acc   <= bias_q4_12_to_acc(b_mem[0]);
                            state <= S_MAC_IN;
                        end
                    end else begin
                        j_idx <= j_idx + 1;
                        i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(b_mem[j_idx + 1]);
                        state <= S_MAC_IN;
                    end
                end

                S_READOUT: begin
                    out_buf[j_idx] <= rd_pack[15:0];
                    ovf_acc        <= ovf_acc | rd_pack[16];
                    if (j_idx == ACT_DIM - 1) begin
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
