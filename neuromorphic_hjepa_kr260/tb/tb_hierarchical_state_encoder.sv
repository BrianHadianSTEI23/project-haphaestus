`timescale 1ns/1ps
module tb_hierarchical_state_encoder;
    logic clk = 0, rst = 1, start = 0;
    logic [15:0] tick = 16'd0;
    logic [8*16-1:0] z_in, z_out;
    logic samp, ovf, busy, done;
    always #5 clk = ~clk;

    hierarchical_state_encoder dut (
        .clk(clk), .rst(rst), .start(start), .hier_tick(tick), .temporal_stride(4'd2),
        .t_steps(5'd4), .readout_mode(1'b0), .leak_factor(16'd57344), .threshold(24'sd32768),
        .z_lower_flat(z_in), .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .z_upper_flat(z_out), .sampled_valid(samp), .overflow_flag(ovf), .busy(busy), .done(done)
    );

    integer fd, rc, i, cyc;
    logic [15:0] zin [0:7], zexp [0:7];

    initial begin
        @(posedge clk); @(posedge clk); rst = 0;
        fd = $fopen("datasets/hse_golden.txt", "r");
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", zin[0], zin[1], zin[2], zin[3], zin[4], zin[5], zin[6], zin[7]);
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", zexp[0], zexp[1], zexp[2], zexp[3], zexp[4], zexp[5], zexp[6], zexp[7]);
        $fclose(fd);
        for (i = 0; i < 8; i = i + 1) z_in[i*16 +: 16] = zin[i];

        // Tick 0: sampled (0 % 2 == 0)
        tick = 16'd0;
        @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
        cyc = 0; while (!done) begin @(posedge clk); cyc = cyc + 1; end
        #1;
        if (!samp) $fatal(1, "Expected sampled_valid=1 on tick 0");
        for (i = 0; i < 8; i = i + 1) begin
            if (z_out[i*16 +: 16] !== zexp[i]) begin
                $display("MISMATCH [HSE] idx=%0d exp=%h got=%h", i, zexp[i], z_out[i*16 +: 16]);
                $fatal(1);
            end
        end

        // Tick 1: skipped (1 % 2 != 0)
        tick = 16'd1;
        @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
        #1;
        if (!done || samp) $fatal(1, "Expected immediate skip (done=1, samp=0) on tick 1");

        $display("PASS: tb_hierarchical_state_encoder (stride=2 verified, 0 mismatches, cyc=%0d)", cyc);
        $finish;
    end
endmodule
