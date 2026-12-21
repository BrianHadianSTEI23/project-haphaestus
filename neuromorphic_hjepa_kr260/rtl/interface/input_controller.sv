// =============================================================================
// input_controller.sv
// AXI4-Stream Input Transaction Framing & Buffer Controller (Section 22).
// Buffers a complete input packet (768 x 32b image words = 3072 RGB bytes +
// 7 x 32b proprioception words = 13 Q4.12 + 2 x 32b action words = 3 Q4.12 =
// 777 words total) and guarantees partially received transactions are NEVER
// launched into the inference core. Flags invalid/overflow frames.
// =============================================================================

module input_controller #(
    parameter int IMG_BYTES   = 3072,
    parameter int PROPRIO_DIM = 13,
    parameter int ACTION_DIM  = 3
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        core_busy,

    // AXI4-Stream Slave Input (32-bit words)
    input  logic [31:0]                 s_axis_tdata,
    input  logic                        s_axis_tvalid,
    input  logic                        s_axis_tlast,
    output logic                        s_axis_tready,

    // Shared RGB image BRAM read port for visual encoder
    input  logic [11:0]                 img_rd_addr,
    output logic [7:0]                  img_rd_data,

    // Buffered sensory & action outputs
    output logic [PROPRIO_DIM*16-1:0]   proprio_out_flat,
    output logic [ACTION_DIM*16-1:0]    action_out_flat,

    // Transaction status
    output logic                        frame_ready,
    output logic                        frame_error,
    input  logic                        consume_frame
);
    localparam int IMG_WORDS     = IMG_BYTES / 4; // 768
    localparam int PROPRIO_WORDS = (PROPRIO_DIM + 1) / 2; // 7
    localparam int ACTION_WORDS  = (ACTION_DIM + 1) / 2;  // 2
    localparam int TOTAL_WORDS   = IMG_WORDS + PROPRIO_WORDS + ACTION_WORDS; // 777

    (* ram_style = "block" *) logic [7:0] img_ram [0:IMG_BYTES-1];
    logic [15:0] proprio_buf [0:PROPRIO_DIM-1];
    logic [15:0] action_buf  [0:ACTION_DIM-1];

    logic [10:0] word_cnt;
    integer k;

    // Combinational read for patch embedding
    assign img_rd_data = img_ram[img_rd_addr];

    genvar g;
    generate
        for (g = 0; g < PROPRIO_DIM; g = g + 1) begin : gen_p
            assign proprio_out_flat[g*16 +: 16] = proprio_buf[g];
        end
        for (g = 0; g < ACTION_DIM; g = g + 1) begin : gen_a
            assign action_out_flat[g*16 +: 16] = action_buf[g];
        end
    endgenerate

    assign s_axis_tready = !core_busy && !frame_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            word_cnt    <= 11'd0;
            frame_ready <= 1'b0;
            frame_error <= 1'b0;
            for (k = 0; k < PROPRIO_DIM; k = k + 1) proprio_buf[k] <= 16'd0;
            for (k = 0; k < ACTION_DIM; k = k + 1)  action_buf[k]  <= 16'd0;
        end else begin
            if (consume_frame) begin
                frame_ready <= 1'b0;
                frame_error <= 1'b0;
            end

            if (s_axis_tvalid && s_axis_tready) begin
                if (word_cnt < IMG_WORDS[10:0]) begin
                    img_ram[{word_cnt[9:0], 2'b00}] <= s_axis_tdata[7:0];
                    img_ram[{word_cnt[9:0], 2'b01}] <= s_axis_tdata[15:8];
                    img_ram[{word_cnt[9:0], 2'b10}] <= s_axis_tdata[23:16];
                    img_ram[{word_cnt[9:0], 2'b11}] <= s_axis_tdata[31:24];
                end else if (word_cnt < (IMG_WORDS + PROPRIO_WORDS)) begin
                    if (((word_cnt - IMG_WORDS) * 2) < PROPRIO_DIM)
                        proprio_buf[(word_cnt - IMG_WORDS) * 2] <= s_axis_tdata[15:0];
                    if (((word_cnt - IMG_WORDS) * 2 + 1) < PROPRIO_DIM)
                        proprio_buf[(word_cnt - IMG_WORDS) * 2 + 1] <= s_axis_tdata[31:16];
                end else if (word_cnt < TOTAL_WORDS) begin
                    if (((word_cnt - IMG_WORDS - PROPRIO_WORDS) * 2) < ACTION_DIM)
                        action_buf[(word_cnt - IMG_WORDS - PROPRIO_WORDS) * 2] <= s_axis_tdata[15:0];
                    if (((word_cnt - IMG_WORDS - PROPRIO_WORDS) * 2 + 1) < ACTION_DIM)
                        action_buf[(word_cnt - IMG_WORDS - PROPRIO_WORDS) * 2 + 1] <= s_axis_tdata[31:16];
                end

                if (s_axis_tlast) begin
                    if (word_cnt == (TOTAL_WORDS - 1)) begin
                        frame_ready <= 1'b1;
                        frame_error <= 1'b0;
                    end else begin
                        // Premature TLAST -> reject partial frame and raise error!
                        frame_ready <= 1'b0;
                        frame_error <= 1'b1;
                    end
                    word_cnt <= 11'd0;
                end else if (word_cnt == (TOTAL_WORDS - 1)) begin
                    // Missing TLAST / buffer overflow -> reject frame and raise error!
                    frame_ready <= 1'b0;
                    frame_error <= 1'b1;
                    word_cnt    <= 11'd0;
                end else begin
                    word_cnt <= word_cnt + 11'd1;
                end
            end
        end
    end
endmodule
