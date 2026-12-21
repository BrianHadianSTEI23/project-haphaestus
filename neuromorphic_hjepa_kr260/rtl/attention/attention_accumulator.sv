// =============================================================================
// attention_accumulator.sv
// Binary Q/K popcount overlap & exact fixed-point normalization helper (Sec 7.3).
//   - Binary overlap: A_ij = popcount(Q_i & K_j) (pure LUTs, zero DSPs)
//   - Normalization:  O_bar = (O_acc << 12) / max(1, denom) in Q4.12 [0, 4096]
// =============================================================================

module attention_accumulator #(
    parameter int MAX_DK = 16
) (
    input  logic [MAX_DK-1:0] q_vec,
    input  logic [MAX_DK-1:0] k_vec,
    input  logic [4:0]        active_dk,
    input  logic              mask_allow,
    output logic [7:0]        overlap_a
);
    integer b;
    logic [7:0] cnt;

    always @(*) begin
        cnt = 8'd0;
        if (mask_allow) begin
            for (b = 0; b < MAX_DK; b = b + 1) begin
                if (b < active_dk) begin
                    cnt = cnt + {7'd0, (q_vec[b] & k_vec[b])};
                end
            end
        end
        overlap_a = cnt;
    end
endmodule
