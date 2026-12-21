// =============================================================================
// spiking_patch_embedding.sv
// Fixed-Point Spiking Patch Embedding + Additive Positional Encoding (Sec 7.1-7.2).
//   I_{p,q,c}  = sum_{r,k,d} W_{r,k,d,c} * s_{pP+r,qP+k,d}[t] + b_c
//   I'_{p,q,c} = sat_q8_16(I_{p,q,c} + P_{p,q,c})
//   Z_{p,q,c}  = LIF(I'_{p,q,c}, u_{p,q,c}[t-1])
//
// Persistent per-(patch, channel) membrane state across simulation steps t=0..T-1.
// Uses pure LUT spike accumulation (zero DSPs for binary rate-coded pixels).
// Exact bit-for-bit match with reference/visual_encoder.py.
// =============================================================================

module spiking_patch_embedding #(
    parameter int IMG_H     = 32,
    parameter int IMG_W     = 32,
    parameter int IMG_C     = 3,
    parameter int PATCH_P   = 4,
    parameter int VIS_CH    = 16,
    parameter int N_PATCHES = (IMG_H / PATCH_P) * (IMG_W / PATCH_P),
    parameter int PATCH_IN  = PATCH_P * PATCH_P * IMG_C,
    parameter W_FILE = "parameters/mock_weights/vis_patch_w.mem",
    parameter B_FILE = "parameters/mock_weights/vis_patch_b.mem",
    parameter P_FILE = "parameters/mock_weights/vis_pos_enc.mem"
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        start_step,
    input  logic                        clear_membranes,
    input  logic [4:0]                  t_step,
    input  logic [4:0]                  t_total,
    input  logic [4:0]                  phase,
    input  logic [15:0]                 leak_factor,
    input  logic signed [23:0]          threshold,

    // Read port into external/shared RGB image BRAM (addr = (r*IMG_W + c)*IMG_C + ch)
    output logic [11:0]                 img_rd_addr,
    input  logic [7:0]                  img_rd_data,

    // Runtime parameter load port
    input  logic                        w_we,
    input  logic [1:0]                  w_sel,      // 0:W, 1:B, 2:PosEnc
    input  logic [10:0]                 w_addr,
    input  logic signed [15:0]          w_data,

    // Outputs: binary patch spikes + BRAM-backed skip currents for residual connection
    input  logic [10:0]                     z_curr_rd_addr,
    output logic signed [23:0]              z_curr_rd_data,
    output logic [N_PATCHES*VIS_CH-1:0]     z_spk_flat,
    output logic                            overflow_flag,
    output logic                            busy,
    output logic                            done
);
    import fixed_point_pkg::*;

    localparam int NP_W = IMG_W / PATCH_P;
    localparam int W_DEPTH = VIS_CH * PATCH_IN;
    localparam int P_DEPTH = N_PATCHES * VIS_CH;

    (* ram_style = "block" *) logic signed [15:0] w_mem      [0:W_DEPTH-1];
    (* ram_style = "distributed" *) logic signed [15:0] b_mem [0:VIS_CH-1];
    (* ram_style = "block" *) logic signed [15:0] pos_mem    [0:P_DEPTH-1];
    (* ram_style = "block" *) logic signed [23:0] u_mem      [0:P_DEPTH-1];
    (* ram_style = "block" *) logic signed [23:0] z_curr_mem [0:P_DEPTH-1];

    initial begin
        if (W_FILE != "") $readmemh(W_FILE, w_mem);
        if (B_FILE != "") $readmemh(B_FILE, b_mem);
        if (P_FILE != "") $readmemh(P_FILE, pos_mem);
    end

    logic [N_PATCHES*VIS_CH-1:0] z_spk_reg;
    assign z_spk_flat     = z_spk_reg;
    assign z_curr_rd_data = z_curr_mem[z_curr_rd_addr];

    typedef enum logic [2:0] {S_IDLE, S_CLEAR, S_LOAD_PX, S_MAC, S_LIF, S_DONE} state_t;
    state_t state;

    logic [6:0]  n_idx;    // 0..63
    logic [4:0]  c_idx;    // 0..15
    logic [5:0]  i_idx;    // 0..47
    logic [10:0] clr_idx;
    logic [4:0]  t_step_reg, t_tot_reg, phase_reg;
    logic [15:0] leak_reg;
    logic signed [23:0] vth_reg;
    logic [PATCH_IN-1:0] patch_spk_buf;
    logic signed [39:0]  acc;
    logic                ovf_acc;

    // Rate encoder for current pixel
    logic        enc_spk;
    logic signed [23:0] enc_curr_unused;
    input_encoder u_rate_enc (
        .mode        (1'b1),
        .x_q4_12     (16'sd0),
        .pixel_u8    (img_rd_data),
        .t_step      (t_step_reg),
        .t_total     (t_tot_reg),
        .phase       (phase_reg),
        .current_out (enc_curr_unused),
        .spike_out   (enc_spk)
    );

    // Address calculation for pixel (pr*P + dr, pc*P + dc, ch)
    logic [3:0] pr, pc;
    logic [2:0] dr, dc, ch_i;
    logic [5:0] pix_in_patch;
    logic [5:0] row_img, col_img;

    always @(*) begin
        pr           = n_idx / NP_W;
        pc           = n_idx % NP_W;
        pix_in_patch = i_idx / IMG_C;
        ch_i         = i_idx % IMG_C;
        dr           = pix_in_patch / PATCH_P;
        dc           = pix_in_patch % PATCH_P;
        row_img      = (pr * PATCH_P) + dr;
        col_img      = (pc * PATCH_P) + dc;
        img_rd_addr  = (({6'd0, row_img} * IMG_W) + {6'd0, col_img}) * IMG_C + {9'd0, ch_i};
    end

    // MAC + PosEnc + LIF combinational datapath
    logic signed [15:0] w_cur, p_cur;
    logic signed [23:0] p_q8;
    logic signed [39:0] mac_term;
    logic [24:0] curr_p, pos_p, dec_p, pre_p, sub_p;
    logic        lif_spk, lif_ovf;
    logic signed [23:0] lif_u_next;

    always @(*) begin
        w_cur    = w_mem[c_idx * PATCH_IN + i_idx];
        mac_term = patch_spk_buf[i_idx] ? ({{24{w_cur[15]}}, w_cur} <<< 12) : 40'sd0;

        curr_p   = acc_to_q8_16_fn(acc);
        p_cur    = pos_mem[n_idx * VIS_CH + c_idx];
        p_q8     = q4_12_to_q8_16(p_cur);
        pos_p    = sat_q8_16_bounds(
            {{24{curr_p[23]}}, curr_p[23:0]} + {{24{p_q8[23]}}, p_q8},
            Q8_16_MIN, Q8_16_MAX
        );
        dec_p    = mul_q8_16_uq0_16_fn(u_mem[n_idx * VIS_CH + c_idx], leak_reg);
        pre_p    = sat_q8_16_bounds(
            {{24{dec_p[23]}}, dec_p[23:0]} + {{24{pos_p[23]}}, pos_p[23:0]},
            Q8_16_MIN, Q8_16_MAX
        );
        lif_spk  = ($signed(pre_p[23:0]) >= vth_reg);
        sub_p    = sat_q8_16_bounds(
            {{24{pre_p[23]}}, pre_p[23:0]} - {{24{vth_reg[23]}}, vth_reg},
            Q8_16_MIN, Q8_16_MAX
        );
        lif_u_next = lif_spk ? sub_p[23:0] : pre_p[23:0];
        lif_ovf    = curr_p[24] | pos_p[24] | dec_p[24] | pre_p[24] | (lif_spk & sub_p[24]);
    end

    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (w_we) begin
            case (w_sel)
                2'd0: if (w_addr < W_DEPTH) w_mem[w_addr]   <= w_data;
                2'd1: if (w_addr < VIS_CH)  b_mem[w_addr]   <= w_data;
                2'd2: if (w_addr < P_DEPTH) pos_mem[w_addr] <= w_data;
                default: ;
            endcase
        end

        if (rst) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            overflow_flag <= 1'b0;
            n_idx         <= 7'd0;
            c_idx         <= 5'd0;
            i_idx         <= 6'd0;
            clr_idx       <= 11'd0;
            t_step_reg    <= 5'd0;
            t_tot_reg     <= 5'd4;
            phase_reg     <= 5'd0;
            leak_reg      <= 16'd57344;
            vth_reg       <= 24'sd32768;
            patch_spk_buf <= '0;
            acc           <= 40'sd0;
            ovf_acc       <= 1'b0;
            z_spk_reg     <= '0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start_step) begin
                    t_step_reg    <= t_step;
                    t_tot_reg     <= (t_total == 5'd0) ? 5'd1 : t_total;
                    phase_reg     <= phase;
                    leak_reg      <= leak_factor;
                    vth_reg       <= threshold;
                    ovf_acc       <= 1'b0;
                    overflow_flag <= 1'b0;
                    n_idx         <= 7'd0;
                    c_idx         <= 5'd0;
                    i_idx         <= 6'd0;
                    clr_idx       <= 11'd0;
                    if (clear_membranes)
                        state <= S_CLEAR;
                    else
                        state <= S_LOAD_PX;
                end

                S_CLEAR: begin
                    u_mem[clr_idx] <= 24'sd0;
                    if (clr_idx == P_DEPTH - 1) begin
                        clr_idx <= 11'd0;
                        i_idx   <= 6'd0;
                        state   <= S_LOAD_PX;
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                    end
                end

                S_LOAD_PX: begin
                    patch_spk_buf[i_idx] <= enc_spk;
                    if (i_idx == PATCH_IN - 1) begin
                        i_idx <= 6'd0;
                        c_idx <= 5'd0;
                        acc   <= bias_q4_12_to_acc(b_mem[0]);
                        state <= S_MAC;
                    end else begin
                        i_idx <= i_idx + 6'd1;
                    end
                end

                S_MAC: begin
                    acc <= acc + mac_term;
                    if (i_idx == PATCH_IN - 1) begin
                        i_idx <= 6'd0;
                        state <= S_LIF;
                    end else begin
                        i_idx <= i_idx + 6'd1;
                    end
                end

                S_LIF: begin
                    u_mem[n_idx * VIS_CH + c_idx]      <= lif_u_next;
                    z_spk_reg[n_idx * VIS_CH + c_idx]  <= lif_spk;
                    z_curr_mem[n_idx * VIS_CH + c_idx] <= pos_p[23:0];
                    ovf_acc                            <= ovf_acc | lif_ovf;
                    if (c_idx == VIS_CH - 1) begin
                        if (n_idx == N_PATCHES - 1) begin
                            overflow_flag <= ovf_acc | lif_ovf;
                            state         <= S_DONE;
                        end else begin
                            n_idx <= n_idx + 7'd1;
                            c_idx <= 5'd0;
                            i_idx <= 6'd0;
                            state <= S_LOAD_PX;
                        end
                    end else begin
                        c_idx <= c_idx + 5'd1;
                        i_idx <= 6'd0;
                        acc   <= bias_q4_12_to_acc(b_mem[c_idx + 1]);
                        state <= S_MAC;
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
