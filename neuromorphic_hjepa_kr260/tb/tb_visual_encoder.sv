`timescale 1ns/1ps
module tb_visual_encoder;
    logic clk = 0, rst = 1, start = 0;
    logic [11:0] img_addr;
    logic [7:0]  img_mem [0:3071];
    logic [7:0]  img_data;
    logic [8*16-1:0]  vis_lat;
    logic [16*16-1:0] glob_r;
    logic ovf, busy, done;
    always #5 clk = ~clk;

    assign img_data = img_mem[img_addr];

    spiking_visual_encoder dut (
        .clk(clk), .rst(rst), .start(start), .t_steps(5'd4), .phase(5'd0),
        .readout_mode(1'b0), .leak_factor(16'd57344), .threshold(24'sd32768),
        .img_rd_addr(img_addr), .img_rd_data(img_data),
        .visual_latent_flat(vis_lat), .global_readout_flat(glob_r),
        .overflow_flag(ovf), .busy(busy), .done(done)
    );

    integer fd, rc, i, cyc;
    logic [15:0] exp_g [0:15], exp_v [0:7];

    initial begin
        $readmemh("datasets/visual_step0_img.mem", img_mem);
        fd = $fopen("datasets/visual_step0_expected.txt", "r");
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
            exp_g[0], exp_g[1], exp_g[2], exp_g[3], exp_g[4], exp_g[5], exp_g[6], exp_g[7],
            exp_g[8], exp_g[9], exp_g[10], exp_g[11], exp_g[12], exp_g[13], exp_g[14], exp_g[15]);
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n",
            exp_v[0], exp_v[1], exp_v[2], exp_v[3], exp_v[4], exp_v[5], exp_v[6], exp_v[7]);
        $fclose(fd);

        @(posedge clk); @(posedge clk); rst = 0;
        @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
        cyc = 0; while (!done) begin @(posedge clk); cyc = cyc + 1; end
        #1;

        for (i = 0; i < 16; i = i + 1) begin
            if (glob_r[i*16 +: 16] !== exp_g[i]) begin
                $display("MISMATCH [VIS_GLOBAL] ch=%0d cyc=%0d exp=%h got=%h", i, cyc, exp_g[i], glob_r[i*16 +: 16]);
                $fatal(1);
            end
        end
        for (i = 0; i < 8; i = i + 1) begin
            if (vis_lat[i*16 +: 16] !== exp_v[i]) begin
                $display("MISMATCH [VIS_LATENT] idx=%0d cyc=%0d exp=%h got=%h", i, cyc, exp_v[i], vis_lat[i*16 +: 16]);
                $fatal(1);
            end
        end
        $display("PASS: tb_visual_encoder (32x32x3 -> 64x16 -> 8 latent, 0 mismatches, cyc=%0d)", cyc);
        $finish;
    end
endmodule
