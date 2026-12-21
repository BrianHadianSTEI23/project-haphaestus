// =============================================================================
// spiking_mlp.sv
// Time-multiplexed 2-Layer LIF MLP Engine (Sections 7.5, 8, 10, 12, 15).
//   H[t] = LIF(X[t] * W1 + b1)
//   Y[t] = LIF(H[t] * W2 + b2)
//   out  = Readout(Y[0..T-1])  (Mode 0: Rate decoding, Mode 1: Membrane decoding)
//
// Hardware Architecture:
//   - Single time-multiplexed MAC datapath (1 DSP for continuous L1; LUT-only for spike L2)
//   - Shared LIF update engine with persistent per-neuron membrane RAM
//   - Runtime-reloadable weight RAMs initialized from .mem files ($readmemh)
// Exact bit-for-bit match with reference/spiking_mlp.py.
// =============================================================================

module spiking_mlp #(
    parameter int IN_DIM      = 13,
    parameter int HIDDEN_DIM  = 16,
    parameter int OUT_DIM     = 8,
    parameter int IN_IS_SPIKE = 0,
    parameter W1_FILE  = "",
    parameter B1_FILE  = "",
    parameter W2_FILE  = "",
    parameter B2_FILE  = ""
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        start,
    input  logic                        clear_before,
    input  logic [4:0]                  t_steps,        // 1..16
    input  logic                        readout_mode,   // 0: rate, 1: membrane
    input  logic [15:0]                 leak_factor,    // UQ0.16
    input  logic signed [23:0]          threshold,      // Q8.16
    input  logic [IN_DIM*16-1:0]        x_in_flat,      // Q4.12 vector (or bit 0 per lane if spike)

    // Runtime weight loading interface (no hardcoded weights)
    input  logic                        w_we,
    input  logic [1:0]                  w_sel,          // 0:W1, 1:B1, 2:W2, 3:B2
    input  logic [11:0]                 w_addr,
    input  logic signed [15:0]          w_data,

    output logic [OUT_DIM*16-1:0]       y_out_flat,     // Q4.12 decoded output
    output logic [OUT_DIM*8-1:0]        spike_cnt_flat, // per-neuron spike count stats
    output logic                        overflow_flag,
    output logic                        busy,
    output logic                        done
);
    import fixed_point_pkg::*;

    localparam int W1_DEPTH = HIDDEN_DIM * IN_DIM;
    localparam int W2_DEPTH = OUT_DIM * HIDDEN_DIM;

    (* ram_style = "distributed" *) logic signed [15:0] w1_mem [0:W1_DEPTH-1];
    (* ram_style = "distributed" *) logic signed [15:0] b1_mem [0:HIDDEN_DIM-1];
    (* ram_style = "distributed" *) logic signed [15:0] w2_mem [0:W2_DEPTH-1];
    (* ram_style = "distributed" *) logic signed [15:0] b2_mem [0:OUT_DIM-1];

    initial begin
        if (W1_FILE != "") $readmemh(W1_FILE, w1_mem);
        if (B1_FILE != "") $readmemh(B1_FILE, b1_mem);
        if (W2_FILE != "") $readmemh(W2_FILE, w2_mem);
        if (B2_FILE != "") $readmemh(B2_FILE, b2_mem);
    end

    // Persistent membrane state storage
    logic signed [23:0] u1_mem [0:HIDDEN_DIM-1];
    logic signed [23:0] u2_mem [0:OUT_DIM-1];
    logic               h_spk  [0:HIDDEN_DIM-1];
    logic [7:0]         y_cnt  [0:OUT_DIM-1];

    // Latched inputs
    logic signed [15:0] x_buf  [0:IN_DIM-1];
    logic signed [15:0] y_buf  [0:OUT_DIM-1];

    typedef enum logic [2:0] {
        S_IDLE    = 3'd0,
        S_L1_MAC  = 3'd1,
        S_L1_LIF  = 3'd2,
        S_L2_MAC  = 3'd3,
        S_L2_LIF  = 3'd4,
        S_READOUT = 3'd5,
        S_DONE    = 3'd6
    } state_t;

    state_t state;
    logic [4:0]         t_idx, t_eff_reg;
    logic               rd_mode_reg;
    logic [15:0]        leak_reg;
    logic signed [23:0] vth_reg;
    integer             j_idx, i_idx, k;

    logic signed [39:0] acc;
    logic               ovf_acc;

    // Shared LIF combinational helper
    logic signed [23:0] lif_u_cur, lif_curr_in;
    logic [24:0]        lif_curr_pack;
    logic [24:0]        lif_dec_pack;
    logic [24:0]        lif_pre_pack;
    logic [24:0]        lif_sub_pack;
    logic               lif_spk;
    logic signed [23:0] lif_u_next;
    logic               lif_ovf;

    always @(*) begin
        lif_curr_pack = acc_to_q8_16_fn(acc);
        lif_curr_in   = lif_curr_pack[23:0];
        lif_u_cur     = (state == S_L1_LIF) ? u1_mem[j_idx] : u2_mem[j_idx];
        lif_dec_pack  = mul_q8_16_uq0_16_fn(lif_u_cur, leak_reg);
        lif_pre_pack  = sat_q8_16_bounds(
            {{24{lif_dec_pack[23]}}, lif_dec_pack[23:0]} + {{24{lif_curr_in[23]}}, lif_curr_in},
            Q8_16_MIN, Q8_16_MAX
        );
        lif_spk       = ($signed(lif_pre_pack[23:0]) >= vth_reg);
        lif_sub_pack  = sat_q8_16_bounds(
            {{24{lif_pre_pack[23]}}, lif_pre_pack[23:0]} - {{24{vth_reg[23]}}, vth_reg},
            Q8_16_MIN, Q8_16_MAX
        );
        lif_u_next    = lif_spk ? lif_sub_pack[23:0] : lif_pre_pack[23:0];
        lif_ovf       = lif_curr_pack[24] | lif_dec_pack[24] | lif_pre_pack[24] | (lif_spk & lif_sub_pack[24]);
    end

    // Pack outputs
    genvar g;
    generate
        for (g = 0; g < OUT_DIM; g = g + 1) begin : gen_out
            assign y_out_flat[g*16 +: 16]    = y_buf[g];
            assign spike_cnt_flat[g*8 +: 8]  = y_cnt[g];
        end
    endgenerate

    assign busy = (state != S_IDLE);

    // MAC product helper signals
    logic signed [15:0] cur_x, cur_w1, cur_w2;
    logic signed [39:0] prod_ext, sum_acc;
    logic [16:0]        rd_q4_12_pack;
    logic [23:0]        rate_num, rate_quot;

    always @(*) begin
        cur_x   = x_buf[i_idx];
        cur_w1  = w1_mem[j_idx * IN_DIM + i_idx];
        cur_w2  = w2_mem[j_idx * HIDDEN_DIM + i_idx];
        if (state == S_L1_MAC) begin
            if (IN_IS_SPIKE != 0)
                prod_ext = cur_x[0] ? ({{24{cur_w1[15]}}, cur_w1} <<< 12) : 40'sd0;
            else
                prod_ext = {{24{cur_x[15]}}, cur_x} * {{24{cur_w1[15]}}, cur_w1};
        end else begin
            prod_ext = h_spk[i_idx] ? ({{24{cur_w2[15]}}, cur_w2} <<< 12) : 40'sd0;
        end
        sum_acc = acc + prod_ext;

        // Readout calculation
        rate_num  = {4'd0, y_cnt[j_idx], 12'd0};
        rate_quot = rate_num / {19'd0, t_eff_reg};
        if (rd_mode_reg == 1'b0)
            rd_q4_12_pack = sat_q4_12_with_flag({24'd0, rate_quot});
        else
            rd_q4_12_pack = q8_16_to_q4_12_with_flag(u2_mem[j_idx]);
    end

    always_ff @(posedge clk) begin
        if (w_we) begin
            case (w_sel)
                2'd0: if (w_addr < W1_DEPTH)   w1_mem[w_addr] <= w_data;
                2'd1: if (w_addr < HIDDEN_DIM) b1_mem[w_addr] <= w_data;
                2'd2: if (w_addr < W2_DEPTH)   w2_mem[w_addr] <= w_data;
                2'd3: if (w_addr < OUT_DIM)    b2_mem[w_addr] <= w_data;
            endcase
        end

        if (rst) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            overflow_flag <= 1'b0;
            acc           <= 40'sd0;
            ovf_acc       <= 1'b0;
            t_idx         <= 5'd0;
            t_eff_reg     <= 5'd4;
            rd_mode_reg   <= 1'b0;
            leak_reg      <= 16'd57344;
            vth_reg       <= 24'sd32768;
            j_idx         <= 0;
            i_idx         <= 0;
            for (k = 0; k < HIDDEN_DIM; k = k + 1) begin
                u1_mem[k] <= 24'sd0;
                h_spk[k]  <= 1'b0;
            end
            for (k = 0; k < OUT_DIM; k = k + 1) begin
                u2_mem[k] <= 24'sd0;
                y_cnt[k]  <= 8'd0;
                y_buf[k]  <= 16'sd0;
            end
            for (k = 0; k < IN_DIM; k = k + 1) begin
                x_buf[k] <= 16'sd0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (k = 0; k < IN_DIM; k = k + 1) begin
                            x_buf[k] <= $signed(x_in_flat[k*16 +: 16]);
                        end
                        if (clear_before) begin
                            for (k = 0; k < HIDDEN_DIM; k = k + 1) u1_mem[k] <= 24'sd0;
                            for (k = 0; k < OUT_DIM; k = k + 1)    u2_mem[k] <= 24'sd0;
                        end
                        for (k = 0; k < OUT_DIM; k = k + 1) y_cnt[k] <= 8'd0;
                        t_eff_reg     <= (t_steps == 5'd0) ? 5'd1 : t_steps;
                        rd_mode_reg   <= readout_mode;
                        leak_reg      <= leak_factor;
                        vth_reg       <= threshold;
                        t_idx         <= 5'd0;
                        j_idx         <= 0;
                        i_idx         <= 0;
                        acc           <= bias_q4_12_to_acc(b1_mem[0]);
                        ovf_acc       <= 1'b0;
                        overflow_flag <= 1'b0;
                        state         <= S_L1_MAC;
                    end
                end

                S_L1_MAC: begin
                    acc <= sum_acc;
                    if (i_idx == IN_DIM - 1) begin
                        i_idx <= 0;
                        state <= S_L1_LIF;
                    end else begin
                        i_idx <= i_idx + 1;
                    end
                end

                S_L1_LIF: begin
                    u1_mem[j_idx] <= lif_u_next;
                    h_spk[j_idx]  <= lif_spk;
                    ovf_acc       <= ovf_acc | lif_ovf;
                    if (j_idx == HIDDEN_DIM - 1) begin
                        j_idx <= 0;
                        i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(b2_mem[0]);
                        state <= S_L2_MAC;
                    end else begin
                        j_idx <= j_idx + 1;
                        i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(b1_mem[j_idx + 1]);
                        state <= S_L1_MAC;
                    end
                end

                S_L2_MAC: begin
                    acc <= sum_acc;
                    if (i_idx == HIDDEN_DIM - 1) begin
                        i_idx <= 0;
                        state <= S_L2_LIF;
                    end else begin
                        i_idx <= i_idx + 1;
                    end
                end

                S_L2_LIF: begin
                    u2_mem[j_idx] <= lif_u_next;
                    if (lif_spk) y_cnt[j_idx] <= y_cnt[j_idx] + 8'd1;
                    ovf_acc <= ovf_acc | lif_ovf;
                    if (j_idx == OUT_DIM - 1) begin
                        if (t_idx == t_eff_reg - 5'd1) begin
                            j_idx <= 0;
                            state <= S_READOUT;
                        end else begin
                            t_idx <= t_idx + 5'd1;
                            j_idx <= 0;
                            i_idx <= 0;
                            acc   <= bias_q4_12_to_acc(b1_mem[0]);
                            state <= S_L1_MAC;
                        end
                    end else begin
                        j_idx <= j_idx + 1;
                        i_idx <= 0;
                        acc   <= bias_q4_12_to_acc(b2_mem[j_idx + 1]);
                        state <= S_L2_MAC;
                    end
                end

                S_READOUT: begin
                    y_buf[j_idx] <= rd_q4_12_pack[15:0];
                    ovf_acc      <= ovf_acc | rd_q4_12_pack[16];
                    if (j_idx == OUT_DIM - 1) begin
                        overflow_flag <= ovf_acc | rd_q4_12_pack[16];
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
