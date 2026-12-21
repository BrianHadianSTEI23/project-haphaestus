`timescale 1ns/1ps
module tb_proprio_encoder;
    logic clk = 0, rst = 1, start = 0, rd_mode = 0;
    logic [13*16-1:0] p_in;
    logic [8*16-1:0]  p_out;
    logic [8*8-1:0]   spk_cnt;
    logic ovf, busy, done;
    always #5 clk = ~clk;

    proprio_encoder dut (
        .clk(clk), .rst(rst), .start(start), .t_steps(5'd4), .readout_mode(rd_mode),
        .leak_factor(16'd57344), .threshold(24'sd32768), .proprio_in_flat(p_in),
        .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .proprio_latent_flat(p_out), .spike_cnt_flat(spk_cnt), .overflow_flag(ovf), .busy(busy), .done(done)
    );

    integer fd, rc, vec_idx, cyc, i, mode_i;
    logic [15:0] vin [0:12], vexp [0:7];

    initial begin
        vec_idx = 0;
        @(posedge clk); @(posedge clk); rst = 0;
        fd = $fopen("datasets/mlp_golden_vectors.txt", "r");
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                mode_i, vin[0], vin[1], vin[2], vin[3], vin[4], vin[5], vin[6], vin[7], vin[8], vin[9], vin[10], vin[11], vin[12],
                vexp[0], vexp[1], vexp[2], vexp[3], vexp[4], vexp[5], vexp[6], vexp[7]);
            if (rc == 22) begin
                for (i = 0; i < 13; i = i + 1) p_in[i*16 +: 16] = vin[i];
                rd_mode = mode_i[0];
                @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
                cyc = 0; while (!done) begin @(posedge clk); cyc = cyc + 1; end
                #1;
                for (i = 0; i < 8; i = i + 1) begin
                    if (p_out[i*16 +: 16] !== vexp[i]) begin
                        $display("MISMATCH [PROPRIO] vec=%0d idx=%0d exp=%h got=%h", vec_idx, i, vexp[i], p_out[i*16 +: 16]);
                        $fatal(1);
                    end
                end
                vec_idx = vec_idx + 1;
            end
        end
        $fclose(fd);
        $display("PASS: tb_proprio_encoder (%0d vectors, 0 mismatches, cyc=%0d)", vec_idx, cyc);
        $finish;
    end
endmodule
