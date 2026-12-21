`timescale 1ns/1ps
module tb_action_encoder;
    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    // Primitive Action Encoder DUT
    logic p_start = 0, p_ovf, p_busy, p_done;
    logic [3*16-1:0] a_in;
    logic [8*16-1:0] a_out;
    logic [8*8-1:0]  p_cnt;

    primitive_action_encoder dut_prim (
        .clk(clk), .rst(rst), .start(p_start), .t_steps(5'd4), .readout_mode(1'b0),
        .leak_factor(16'd57344), .threshold(24'sd32768), .action_in_flat(a_in),
        .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .action_latent_flat(a_out), .spike_cnt_flat(p_cnt), .overflow_flag(p_ovf), .busy(p_busy), .done(p_done)
    );

    // Macro Action Encoder (Recurrent ALIF) DUT
    logic m_start = 0, m_ovf, m_busy, m_done;
    logic [2*8*16-1:0] seq_in;
    logic [8*16-1:0]   m_out;
    logic [8*8-1:0]    m_cnt;

    macro_action_encoder dut_macro (
        .clk(clk), .rst(rst), .start(m_start), .t_steps(5'd4), .readout_mode(1'b0),
        .beta_u(16'd57344), .beta_b(16'd57344), .v_base(24'sd32768), .rho(16'sd1024),
        .action_seq_flat(seq_in), .w_we(1'b0), .w_sel(2'd0), .w_addr(10'd0), .w_data(16'sd0),
        .macro_latent_flat(m_out), .spike_cnt_flat(m_cnt), .overflow_flag(m_ovf), .busy(m_busy), .done(m_done)
    );

    integer fd, rc, i, vec_idx, p_cyc, m_cyc;
    logic [15:0] av [0:2], exp_a [0:7], m0 [0:7], m1 [0:7], mexp [0:7];

    initial begin
        vec_idx = 0;
        @(posedge clk); @(posedge clk); rst = 0;

        // Test Primitive Action Encoder
        fd = $fopen("datasets/prim_action_golden.txt", "r");
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h\n",
                av[0], av[1], av[2],
                exp_a[0], exp_a[1], exp_a[2], exp_a[3], exp_a[4], exp_a[5], exp_a[6], exp_a[7]);
            if (rc == 11) begin
                for (i = 0; i < 3; i = i + 1) a_in[i*16 +: 16] = av[i];
                @(negedge clk); p_start = 1; @(posedge clk); @(negedge clk); p_start = 0;
                p_cyc = 0; while (!p_done) begin @(posedge clk); p_cyc = p_cyc + 1; end
                #1;
                for (i = 0; i < 8; i = i + 1) begin
                    if (a_out[i*16 +: 16] !== exp_a[i]) begin
                        $display("MISMATCH [PRIM_ACT] vec=%0d idx=%0d exp=%h got=%h", vec_idx, i, exp_a[i], a_out[i*16 +: 16]);
                        $fatal(1);
                    end
                end
                vec_idx = vec_idx + 1;
            end
        end
        $fclose(fd);

        // Test Recurrent ALIF Macro-Action Encoder
        fd = $fopen("datasets/macro_action_golden.txt", "r");
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", m0[0], m0[1], m0[2], m0[3], m0[4], m0[5], m0[6], m0[7]);
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", m1[0], m1[1], m1[2], m1[3], m1[4], m1[5], m1[6], m1[7]);
        rc = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", mexp[0], mexp[1], mexp[2], mexp[3], mexp[4], mexp[5], mexp[6], mexp[7]);
        $fclose(fd);
        for (i = 0; i < 8; i = i + 1) begin
            seq_in[i*16 +: 16]         = m0[i];
            seq_in[(8 + i)*16 +: 16]   = m1[i];
        end
        @(negedge clk); m_start = 1; @(posedge clk); @(negedge clk); m_start = 0;
        m_cyc = 0; while (!m_done) begin @(posedge clk); m_cyc = m_cyc + 1; end
        #1;
        for (i = 0; i < 8; i = i + 1) begin
            if (m_out[i*16 +: 16] !== mexp[i]) begin
                $display("MISMATCH [MACRO_ACT] idx=%0d exp=%h got=%h", i, mexp[i], m_out[i*16 +: 16]);
                $fatal(1);
            end
        end

        $display("PASS: tb_action_encoder (%0d prim vectors cyc=%0d + macro ALIF cyc=%0d, 0 mismatches)", vec_idx, p_cyc, m_cyc);
        $finish;
    end
endmodule
