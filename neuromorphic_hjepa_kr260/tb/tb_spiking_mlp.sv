`timescale 1ns/1ps
module tb_spiking_mlp;
    logic clk = 0, rst = 1, start = 0, rd_mode = 0;
    logic [13*16-1:0] x_in;
    logic [8*16-1:0]  y_out;
    logic [8*8-1:0]   spk_cnt;
    logic ovf, busy, done;

    always #5 clk = ~clk;

    spiking_mlp #(
        .IN_DIM(13), .HIDDEN_DIM(16), .OUT_DIM(8), .IN_IS_SPIKE(0),
        .W1_FILE("parameters/mock_weights/proprio_w1.mem"),
        .B1_FILE("parameters/mock_weights/proprio_b1.mem"),
        .W2_FILE("parameters/mock_weights/proprio_w2.mem"),
        .B2_FILE("parameters/mock_weights/proprio_b2.mem")
    ) dut (
        .clk(clk), .rst(rst), .start(start), .clear_before(1'b1),
        .t_steps(5'd4), .readout_mode(rd_mode),
        .leak_factor(16'd57344), .threshold(24'sd32768),
        .x_in_flat(x_in), .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .y_out_flat(y_out), .spike_cnt_flat(spk_cnt), .overflow_flag(ovf), .busy(busy), .done(done)
    );

    integer fd, rc, vec_idx, cyc, total_cyc, i, mode_i;
    logic [15:0] vin [0:12];
    logic [15:0] vexp [0:7];

    initial begin
        vec_idx = 0; total_cyc = 0;
        @(posedge clk); @(posedge clk); rst = 0;
        fd = $fopen("datasets/mlp_golden_vectors.txt", "r");
        if (fd == 0) $fatal(1, "Cannot open datasets/mlp_golden_vectors.txt");
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                mode_i, vin[0], vin[1], vin[2], vin[3], vin[4], vin[5], vin[6], vin[7], vin[8], vin[9], vin[10], vin[11], vin[12],
                vexp[0], vexp[1], vexp[2], vexp[3], vexp[4], vexp[5], vexp[6], vexp[7]);
            if (rc == 22) begin
                for (i = 0; i < 13; i = i + 1) x_in[i*16 +: 16] = vin[i];
                rd_mode = mode_i[0];
                @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
                cyc = 0;
                while (!done) begin @(posedge clk); cyc = cyc + 1; end
                total_cyc = total_cyc + cyc;
                #1;
                for (i = 0; i < 8; i = i + 1) begin
                    if (y_out[i*16 +: 16] !== vexp[i]) begin
                        $display("MISMATCH [MLP] vec=%0d idx=%0d cyc=%0d exp=%h got=%h",
                                 vec_idx, i, cyc, vexp[i], y_out[i*16 +: 16]);
                        $fatal(1);
                    end
                end
                vec_idx = vec_idx + 1;
            end
        end
        $fclose(fd);
        $display("PASS: tb_spiking_mlp (%0d vectors, 0 mismatches, avg_cyc=%0d)", vec_idx, total_cyc / vec_idx);
        $finish;
    end
endmodule
