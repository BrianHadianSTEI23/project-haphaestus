`timescale 1ns/1ps
module tb_spiking_predictor;
    logic clk = 0, rst = 1, start = 0;
    logic [3:0] n_tok = 4'd2;
    logic [4*8*16-1:0] z_ctx, a_ctx;
    logic [8*16-1:0]   pred_out;
    logic [8*8-1:0]    spk_cnt;
    logic ovf, busy, done;
    always #5 clk = ~clk;

    spiking_predictor #(.MAX_CTX(4), .LATENT_DIM(8), .ACT_DIM(8), .D_MODEL(8), .D_FF(16),
                        .PREFIX("parameters/mock_weights/pred_l1")) dut (
        .clk(clk), .rst(rst), .start(start), .n_tokens(n_tok), .t_steps(5'd4),
        .readout_mode(1'b0), .action_mod_en(1'b1), .num_heads(3'd1),
        .leak_factor(16'd57344), .threshold(24'sd32768),
        .z_ctx_flat(z_ctx), .a_ctx_flat(a_ctx),
        .w_we(1'b0), .w_sel(5'd0), .w_addr(10'd0), .w_data(16'sd0),
        .pred_latent_flat(pred_out), .spike_cnt_flat(spk_cnt), .overflow_flag(ovf), .busy(busy), .done(done)
    );

    integer fd, rc, i, step, cyc, cyc_sum;
    logic [15:0] rows [0:9][0:7];
    logic [15:0] t0, t1, t2, t3, t4, t5, t6, t7;

    initial begin
        @(posedge clk); @(posedge clk); rst = 0;
        fd = $fopen("datasets/predictor_golden.txt", "r");
        for (step = 0; step < 10; step = step + 1) begin
            rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", t0, t1, t2, t3, t4, t5, t6, t7);
            rows[step][0] = t0; rows[step][1] = t1; rows[step][2] = t2; rows[step][3] = t3;
            rows[step][4] = t4; rows[step][5] = t5; rows[step][6] = t6; rows[step][7] = t7;
        end
        $fclose(fd);

        // Initial 2-token context
        z_ctx = '0; a_ctx = '0;
        for (i = 0; i < 8; i = i + 1) begin
            z_ctx[(0*8+i)*16 +: 16] = rows[0][i];
            z_ctx[(1*8+i)*16 +: 16] = rows[1][i];
            a_ctx[(0*8+i)*16 +: 16] = rows[2][i];
            a_ctx[(1*8+i)*16 +: 16] = rows[3][i];
        end

        // Run 3-step autoregressive rollout with changing actions (zero, pos_fwd, lateral)
        cyc_sum = 0;
        for (step = 0; step < 3; step = step + 1) begin
            n_tok = 4'd2 + step[3:0];
            if (n_tok > 4'd4) n_tok = 4'd4;
            @(negedge clk); start = 1; @(posedge clk); @(negedge clk); start = 0;
            cyc = 0; while (!done) begin @(posedge clk); cyc = cyc + 1; end
            cyc_sum = cyc_sum + cyc;
            #1;
            for (i = 0; i < 8; i = i + 1) begin
                if (pred_out[i*16 +: 16] !== rows[7 + step][i]) begin
                    $display("MISMATCH [PRED] rollout_step=%0d idx=%0d cyc=%0d exp=%h got=%h",
                             step + 1, i, cyc, rows[7 + step][i], pred_out[i*16 +: 16]);
                    $fatal(1);
                end
            end
            // Autoregressively append predicted latent & next future action
            if (step < 2) begin
                for (i = 0; i < 8; i = i + 1) begin
                    z_ctx[((2 + step)*8 + i)*16 +: 16] = pred_out[i*16 +: 16];
                    a_ctx[((2 + step)*8 + i)*16 +: 16] = rows[4 + step][i];
                end
            end
        end

        $display("PASS: tb_spiking_predictor (3-step autoregressive rollout w/ action transitions, 0 mismatches, total_cyc=%0d)", cyc_sum);
        $finish;
    end
endmodule
