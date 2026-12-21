// =============================================================================
// output_controller.sv
// AXI4-Stream Master Output Controller (Section 22).
// Holds predicted L1/L2 latent rollout words + metadata stable until accepted
// by downstream receiver (valid/ready handshaking).
// =============================================================================

module output_controller #(
    parameter int LATENT_DIM  = 8,
    parameter int MAX_HORIZON = 4
) (
    input  logic                                   clk,
    input  logic                                   rst,
    input  logic                                   capture_en,
    input  logic [3:0]                             horizon,
    input  logic                                   l2_updated,
    input  logic                                   overflow_flag,
    input  logic [LATENT_DIM*16-1:0]               fused_l1_flat,
    input  logic [MAX_HORIZON*LATENT_DIM*16-1:0]   l1_rollout_flat,
    input  logic [MAX_HORIZON*LATENT_DIM*16-1:0]   l2_rollout_flat,

    // AXI4-Stream Master Output (32-bit words, 2 Q4.12 lanes per word)
    output logic [31:0]                            m_axis_tdata,
    output logic                                   m_axis_tvalid,
    output logic                                   m_axis_tlast,
    input  logic                                   m_axis_tready,
    output logic                                   busy
);
    localparam int WORDS_PER_LAT = LATENT_DIM / 2; // 4 words per 8-dim latent
    localparam int MAX_WORDS     = 1 + WORDS_PER_LAT + (2 * MAX_HORIZON * WORDS_PER_LAT); // 37 max

    logic [31:0] out_fifo [0:MAX_WORDS-1];
    logic [6:0]  rd_idx, total_words;
    logic        sending;
    integer k, h;

    assign busy          = sending;
    assign m_axis_tvalid = sending;
    assign m_axis_tdata  = out_fifo[rd_idx];
    assign m_axis_tlast  = sending && (rd_idx == total_words - 7'd1);

    always_ff @(posedge clk) begin
        if (rst) begin
            sending     <= 1'b0;
            rd_idx      <= 7'd0;
            total_words <= 7'd1;
            for (k = 0; k < MAX_WORDS; k = k + 1) out_fifo[k] <= 32'd0;
        end else begin
            if (capture_en && !sending) begin
                // Word 0: Header metadata {horizon[3:0], l2_updated, overflow, 26'd0}
                out_fifo[0] <= {26'd0, overflow_flag, l2_updated, horizon};
                // Words 1..4: Fused L1 latent
                for (k = 0; k < WORDS_PER_LAT; k = k + 1)
                    out_fifo[1 + k] <= fused_l1_flat[k*32 +: 32];
                // L1 Rollout words
                for (h = 0; h < MAX_HORIZON; h = h + 1)
                    for (k = 0; k < WORDS_PER_LAT; k = k + 1)
                        out_fifo[1 + WORDS_PER_LAT + h*WORDS_PER_LAT + k] <=
                            l1_rollout_flat[(h*LATENT_DIM*16) + k*32 +: 32];
                // L2 Rollout words
                for (h = 0; h < MAX_HORIZON; h = h + 1)
                    for (k = 0; k < WORDS_PER_LAT; k = k + 1)
                        out_fifo[1 + WORDS_PER_LAT + MAX_HORIZON*WORDS_PER_LAT + h*WORDS_PER_LAT + k] <=
                            l2_rollout_flat[(h*LATENT_DIM*16) + k*32 +: 32];

                total_words <= MAX_WORDS[6:0];
                rd_idx      <= 7'd0;
                sending     <= 1'b1;
            end else if (sending && m_axis_tready) begin
                if (rd_idx == total_words - 7'd1) begin
                    sending <= 1'b0;
                    rd_idx  <= 7'd0;
                end else begin
                    rd_idx  <= rd_idx + 7'd1;
                end
            end
        end
    end
endmodule
