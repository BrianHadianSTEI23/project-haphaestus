// =============================================================================
// spiking_attention.sv
// Custom Binary Spike-Driven QK Attention Engine (Section 7.3 & 13.3).
// Inspired by SDSA (custom binary popcount QK attention; NOT canonical SDSA).
//
// Features:
//   - Configurable MAX_TOKENS & D_MODEL, runtime n_tokens & num_heads (1,2,4)
//   - Hardware causal masking via causal_mask.sv
//   - Pure LUT binary Q/K popcount via attention_accumulator.sv (zero DSPs)
//   - Deterministic value accumulation & exact Q4.12 normalization:
//       O_bar[i,d] = (O[i,d] << 12) / max(1, sum_j A[i,j])
// Exact bit-for-bit match with reference/spiking_attention.py.
// =============================================================================

module spiking_attention #(
    parameter int MAX_TOKENS = 64,
    parameter int D_MODEL    = 16
) (
    input  logic                                clk,
    input  logic                                rst,
    input  logic                                start,
    input  logic [7:0]                          n_tokens,      // 1..MAX_TOKENS
    input  logic                                causal_en,
    input  logic [2:0]                          num_heads,     // 1, 2, or 4
    input  logic [MAX_TOKENS*D_MODEL-1:0]       q_flat,        // binary spikes
    input  logic [MAX_TOKENS*D_MODEL-1:0]       k_flat,        // binary spikes
    input  logic [MAX_TOKENS*D_MODEL-1:0]       v_flat,        // binary spikes
    input  logic [10:0]                         out_rd_addr,   // BRAM read port for large N
    output logic [15:0]                         out_rd_data,
    output logic [MAX_TOKENS*D_MODEL*16-1:0]    out_q4_12_flat,// Q4.12 output [0..4096]
    output logic                                busy,
    output logic                                done
);
    logic [D_MODEL-1:0] q_mem   [0:MAX_TOKENS-1];
    logic [D_MODEL-1:0] k_mem   [0:MAX_TOKENS-1];
    logic [D_MODEL-1:0] v_mem   [0:MAX_TOKENS-1];
    (* ram_style = "block" *) logic [15:0] out_mem [0:MAX_TOKENS*D_MODEL-1];
    logic [7:0]         row_a   [0:MAX_TOKENS-1];

    assign out_rd_data = out_mem[out_rd_addr];

    typedef enum logic [2:0] {
        S_IDLE  = 3'd0,
        S_SCORE = 3'd1,
        S_AGG   = 3'd2,
        S_NORM  = 3'd3,
        S_DONE  = 3'd4
    } state_t;

    state_t state;
    logic [7:0]  n_tok_reg;
    logic        causal_reg;
    logic [2:0]  heads_reg;
    logic [4:0]  dk_reg;
    logic [2:0]  h_idx;
    logic [7:0]  i_idx, j_idx;
    logic [4:0]  d_idx;
    logic [15:0] denom_acc;
    logic [15:0] val_acc;
    integer k;

    // Hardware causal mask instance
    logic mask_allow;
    causal_mask #(.IDX_W(8)) u_causal_mask (
        .causal_en  (causal_reg),
        .query_idx  (i_idx),
        .key_idx    (j_idx),
        .mask_allow (mask_allow)
    );

    // Extract current head slice for Q[i] and K[j]
    logic [D_MODEL-1:0] q_head_vec, k_head_vec;
    logic [7:0]         overlap_a;
    logic [7:0]         d_base;

    always @(*) begin
        d_base = {5'd0, h_idx} * {3'd0, dk_reg};
        q_head_vec = q_mem[i_idx] >> d_base;
        k_head_vec = k_mem[j_idx] >> d_base;
    end

    attention_accumulator #(.MAX_DK(D_MODEL)) u_attn_accum (
        .q_vec      (q_head_vec),
        .k_vec      (k_head_vec),
        .active_dk  (dk_reg),
        .mask_allow (mask_allow),
        .overlap_a  (overlap_a)
    );

    // Exact normalization: (val_acc << 12) / max(1, denom_acc)
    logic [27:0] norm_num;
    logic [15:0] eff_denom;
    logic [27:0] norm_quot;
    logic [D_MODEL-1:0] v_row_j;
    logic               v_bit_jd;

    always @(*) begin
        v_row_j   = v_mem[j_idx];
        v_bit_jd  = v_row_j[d_base + {3'd0, d_idx}];
        eff_denom = (denom_acc == 16'd0) ? 16'd1 : denom_acc;
        norm_num  = {val_acc, 12'd0};
        norm_quot = norm_num / {12'd0, eff_denom};
    end

    genvar g;
    generate
        for (g = 0; g < MAX_TOKENS*D_MODEL; g = g + 1) begin : gen_out
            assign out_q4_12_flat[g*16 +: 16] = out_mem[g];
        end
    endgenerate

    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            state      <= S_IDLE;
            done       <= 1'b0;
            n_tok_reg  <= 8'd1;
            causal_reg <= 1'b0;
            heads_reg  <= 3'd1;
            dk_reg     <= D_MODEL[4:0];
            h_idx      <= 3'd0;
            i_idx      <= 8'd0;
            j_idx      <= 8'd0;
            d_idx      <= 5'd0;
            denom_acc  <= 16'd0;
            val_acc    <= 16'd0;
            for (k = 0; k < MAX_TOKENS; k = k + 1) begin
                q_mem[k] <= '0;
                k_mem[k] <= '0;
                v_mem[k] <= '0;
                row_a[k] <= 8'd0;
            end
            for (k = 0; k < MAX_TOKENS*D_MODEL; k = k + 1) out_mem[k] <= 16'd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    for (k = 0; k < MAX_TOKENS; k = k + 1) begin
                        q_mem[k] <= q_flat[k*D_MODEL +: D_MODEL];
                        k_mem[k] <= k_flat[k*D_MODEL +: D_MODEL];
                        v_mem[k] <= v_flat[k*D_MODEL +: D_MODEL];
                    end
                    n_tok_reg  <= (n_tokens == 8'd0) ? 8'd1 : n_tokens;
                    causal_reg <= causal_en;
                    if (num_heads == 3'd4 && (D_MODEL >= 4)) begin
                        heads_reg <= 3'd4;
                        dk_reg    <= D_MODEL[4:0] >> 2;
                    end else if (num_heads == 3'd2 && (D_MODEL >= 2)) begin
                        heads_reg <= 3'd2;
                        dk_reg    <= D_MODEL[4:0] >> 1;
                    end else begin
                        heads_reg <= 3'd1;
                        dk_reg    <= D_MODEL[4:0];
                    end
                    h_idx     <= 3'd0;
                    i_idx     <= 8'd0;
                    j_idx     <= 8'd0;
                    d_idx     <= 5'd0;
                    denom_acc <= 16'd0;
                    val_acc   <= 16'd0;
                    state     <= S_SCORE;
                end

                S_SCORE: begin
                    row_a[j_idx] <= overlap_a;
                    denom_acc    <= denom_acc + {8'd0, overlap_a};
                    if (j_idx == n_tok_reg - 8'd1) begin
                        j_idx   <= 8'd0;
                        d_idx   <= 5'd0;
                        val_acc <= 16'd0;
                        state   <= S_AGG;
                    end else begin
                        j_idx <= j_idx + 8'd1;
                    end
                end

                S_AGG: begin
                    if (v_bit_jd) val_acc <= val_acc + {8'd0, row_a[j_idx]};
                    if (j_idx == n_tok_reg - 8'd1) begin
                        state <= S_NORM;
                    end else begin
                        j_idx <= j_idx + 8'd1;
                    end
                end

                S_NORM: begin
                    out_mem[i_idx * D_MODEL + d_base + {3'd0, d_idx}] <= norm_quot[15:0];
                    if (d_idx == dk_reg - 5'd1) begin
                        if (i_idx == n_tok_reg - 8'd1) begin
                            if (h_idx == heads_reg - 3'd1) begin
                                state <= S_DONE;
                            end else begin
                                h_idx     <= h_idx + 3'd1;
                                i_idx     <= 8'd0;
                                j_idx     <= 8'd0;
                                denom_acc <= 16'd0;
                                state     <= S_SCORE;
                            end
                        end else begin
                            i_idx     <= i_idx + 8'd1;
                            j_idx     <= 8'd0;
                            denom_acc <= 16'd0;
                            state     <= S_SCORE;
                        end
                    end else begin
                        d_idx   <= d_idx + 5'd1;
                        j_idx   <= 8'd0;
                        val_acc <= 16'd0;
                        state   <= S_AGG;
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
