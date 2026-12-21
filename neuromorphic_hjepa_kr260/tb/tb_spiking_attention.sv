`timescale 1ns/1ps
module tb_spiking_attention;
    logic clk = 0, rst = 1, start = 0, causal_en = 0;
    logic [2:0] num_heads = 3'd1;
    logic [4*8-1:0] q_flat, k_flat, v_flat;
    logic [4*8*16-1:0] out_flat;
    logic busy, done;

    always #5 clk = ~clk;

    spiking_attention #(.MAX_TOKENS(4), .D_MODEL(8)) dut (
        .clk(clk), .rst(rst), .start(start), .n_tokens(8'd4),
        .causal_en(causal_en), .num_heads(num_heads),
        .q_flat(q_flat), .k_flat(k_flat), .v_flat(v_flat),
        .out_rd_addr(11'd0), .out_rd_data(),
        .out_q4_12_flat(out_flat), .busy(busy), .done(done)
    );

    integer fd, rc, vec_idx, cyc, i, c_i, h_i;
    logic [7:0] qv [0:3], kv [0:3], vv [0:3];
    logic [15:0] exp_o [0:31];

    initial begin
        vec_idx = 0;
        @(posedge clk); @(posedge clk); rst = 0;
        fd = $fopen("datasets/attention_golden_vectors.txt", "r");
        if (fd == 0) $fatal(1, "Cannot open datasets/attention_golden_vectors.txt");
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %d %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                c_i, h_i,
                qv[0], qv[1], qv[2], qv[3], kv[0], kv[1], kv[2], kv[3], vv[0], vv[1], vv[2], vv[3],
                exp_o[0], exp_o[1], exp_o[2], exp_o[3], exp_o[4], exp_o[5], exp_o[6], exp_o[7],
                exp_o[8], exp_o[9], exp_o[10], exp_o[11], exp_o[12], exp_o[13], exp_o[14], exp_o[15],
                exp_o[16], exp_o[17], exp_o[18], exp_o[19], exp_o[20], exp_o[21], exp_o[22], exp_o[23],
                exp_o[24], exp_o[25], exp_o[26], exp_o[27], exp_o[28], exp_o[29], exp_o[30], exp_o[31]);
            if (rc == 46) begin
                causal_en = c_i[0];
                num_heads = h_i[2:0];
                for (i = 0; i < 4; i = i + 1) begin
                    q_flat[i*8 +: 8] = qv[i];
                    k_flat[i*8 +: 8] = kv[i];
                    v_flat[i*8 +: 8] = vv[i];
                end
                @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
                cyc = 0;
                while (!done) begin @(posedge clk); cyc = cyc + 1; end
                #1;
                for (i = 0; i < 32; i = i + 1) begin
                    if (out_flat[i*16 +: 16] !== exp_o[i]) begin
                        $display("MISMATCH [ATTN] vec=%0d idx=%0d cyc=%0d exp=%h got=%h",
                                 vec_idx, i, cyc, exp_o[i], out_flat[i*16 +: 16]);
                        $fatal(1);
                    end
                end
                vec_idx = vec_idx + 1;
            end
        end
        $fclose(fd);
        $display("PASS: tb_spiking_attention (%0d cases incl causal & multi-head, 0 mismatches, last_cyc=%0d)", vec_idx, cyc);
        $finish;
    end
endmodule
