`timescale 1ns/1ps
// =============================================================================
// tb_hierarchical_model.sv
// Full System Self-Checking Verification of hjepa_snn_top (AXI4-Lite +
// AXI4-Stream + 2-Level Hierarchical Model + Autoregressive Rollout).
// Tests:
//   1. Invalid premature TLAST transaction rejection (error flag check)
//   2. 3 back-to-back full-model inference frames (tick 0: L1+L2, tick 1: L1 only,
//      tick 2: L1+L2 with multi-token history & macro-action window)
//   3. Exact bit-for-bit comparison vs Python golden reference
//   4. Hardware cycle counter readout via AXI4-Lite
// =============================================================================

module tb_hierarchical_model;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk; // 100 MHz

    // AXI4-Lite
    logic [7:0]  awaddr = 0, araddr = 0;
    logic        awvalid = 0, wvalid = 0, bready = 1, arvalid = 0, rready = 1;
    logic [31:0] wdata = 0, rdata;
    logic [3:0]  wstrb = 4'hF;
    logic        awready, wready, bvalid, arready, rvalid;
    logic [1:0]  bresp, rresp;

    // AXI4-Stream In/Out
    logic [31:0] s_tdata = 0, m_tdata;
    logic        s_tvalid = 0, s_tlast = 0, s_tready;
    logic        m_tvalid, m_tlast, m_tready = 1;
    logic        st_busy, st_done, st_error;

    hjepa_snn_top dut (
        .clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tlast(s_tlast), .s_axis_tready(s_tready),
        .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tlast(m_tlast), .m_axis_tready(m_tready),
        .status_busy(st_busy), .status_done(st_done), .status_error(st_error)
    );

    task automatic axi_write(input logic [7:0] addr, input logic [31:0] val);
        begin
            @(negedge clk);
            awaddr = addr; awvalid = 1; wdata = val; wvalid = 1;
            #1;
            while (!(awready && wready)) begin @(negedge clk); #1; end
            @(posedge clk);
            @(negedge clk);
            awvalid = 0; wvalid = 0;
            while (!bvalid) @(posedge clk);
            @(negedge clk);
        end
    endtask

    task automatic axi_read(input logic [7:0] addr, output logic [31:0] val);
        begin
            @(negedge clk);
            araddr = addr; arvalid = 1;
            #1;
            while (!arready) begin @(negedge clk); #1; end
            @(posedge clk);
            @(negedge clk);
            arvalid = 0;
            while (!rvalid) @(posedge clk);
            val = rdata;
            @(negedge clk);
        end
    endtask

    logic [7:0]  img0 [0:3071], img1 [0:3071], img2 [0:3071];
    logic [31:0] out_words [0:63];
    logic [15:0] pr [0:12], ac [0:2], exp_f [0:7], exp_l1a [0:7], exp_l1b [0:7], exp_l2a [0:7];
    logic [31:0] reg_val, cyc_tot, cyc_enc, cyc_p1, cyc_l2;
    integer fd, rc, tick_i, exp_l2u, w, i, step_idx, out_cnt;

    task automatic send_frame(input integer s_idx);
        logic [31:0] word;
        begin
            // 768 image words
            for (w = 0; w < 768; w = w + 1) begin
                if (s_idx == 0)      word = {img0[w*4+3], img0[w*4+2], img0[w*4+1], img0[w*4+0]};
                else if (s_idx == 1) word = {img1[w*4+3], img1[w*4+2], img1[w*4+1], img1[w*4+0]};
                else                 word = {img2[w*4+3], img2[w*4+2], img2[w*4+1], img2[w*4+0]};
                @(negedge clk); s_tdata = word; s_tvalid = 1; s_tlast = 0; #1;
                while (!s_tready) begin @(negedge clk); #1; end
                @(posedge clk);
            end
            // 7 proprio words (13 Q4.12)
            for (w = 0; w < 7; w = w + 1) begin
                word = { (w*2+1 < 13) ? pr[w*2+1] : 16'd0, pr[w*2] };
                @(negedge clk); s_tdata = word; s_tvalid = 1; s_tlast = 0; #1;
                while (!s_tready) begin @(negedge clk); #1; end
                @(posedge clk);
            end
            // 2 action words (3 Q4.12)
            @(negedge clk); s_tdata = {ac[1], ac[0]}; s_tvalid = 1; s_tlast = 0; #1;
            while (!s_tready) begin @(negedge clk); #1; end
            @(posedge clk);
            @(negedge clk); s_tdata = {16'd0, ac[2]}; s_tvalid = 1; s_tlast = 1; #1;
            while (!s_tready) begin @(negedge clk); #1; end
            @(posedge clk);
            @(negedge clk); s_tvalid = 0; s_tlast = 0;
        end
    endtask

    initial begin
        $readmemh("datasets/model_img_step0.mem", img0);
        $readmemh("datasets/model_img_step1.mem", img1);
        $readmemh("datasets/model_img_step2.mem", img2);

        @(posedge clk); @(posedge clk); rst_n = 1;

        // Check Version ID via AXI4-Lite
        axi_read(8'h3C, reg_val);
        if (reg_val !== 32'h484A_0100) $fatal(1, "Bad VERSION_ID: %h", reg_val);

        // Test 1: Premature TLAST invalid transaction check
        @(negedge clk); s_tdata = 32'hDEAD_BEEF; s_tvalid = 1; s_tlast = 1;
        @(posedge clk); @(negedge clk); s_tvalid = 0; s_tlast = 0;
        @(posedge clk); #1;
        if (!st_error) $fatal(1, "Expected st_error=1 on invalid premature TLAST frame");

        // Configure T=4, horizon=2, readout=0 (rate), L1=1, L2=1, stride=2
        axi_write(8'h08, 32'h0000_0204);
        axi_write(8'h0C, 32'h0000_0203);

        // Test 2: 3 Back-to-Back Full Hierarchical Inferences
        fd = $fopen("datasets/hierarchical_model_golden.txt", "r");
        for (step_idx = 0; step_idx < 3; step_idx = step_idx + 1) begin
            rc = $fscanf(fd, "%d %d %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                tick_i, exp_l2u,
                pr[0], pr[1], pr[2], pr[3], pr[4], pr[5], pr[6], pr[7], pr[8], pr[9], pr[10], pr[11], pr[12],
                ac[0], ac[1], ac[2],
                exp_f[0], exp_f[1], exp_f[2], exp_f[3], exp_f[4], exp_f[5], exp_f[6], exp_f[7],
                exp_l1a[0], exp_l1a[1], exp_l1a[2], exp_l1a[3], exp_l1a[4], exp_l1a[5], exp_l1a[6], exp_l1a[7],
                exp_l1b[0], exp_l1b[1], exp_l1b[2], exp_l1b[3], exp_l1b[4], exp_l1b[5], exp_l1b[6], exp_l1b[7],
                exp_l2a[0], exp_l2a[1], exp_l2a[2], exp_l2a[3], exp_l2a[4], exp_l2a[5], exp_l2a[6], exp_l2a[7]);

            send_frame(step_idx);
            axi_write(8'h00, 32'h0000_0001); // Start inference

            // Capture AXI4-Stream output packet
            out_cnt = 0;
            begin : rx_loop
                logic rx_done;
                rx_done = 1'b0;
                while (!rx_done) begin
                    @(posedge clk);
                    if (m_tvalid && m_tready) begin
                        out_words[out_cnt] = m_tdata;
                        out_cnt = out_cnt + 1;
                        if (m_tlast) rx_done = 1'b1;
                    end
                end
            end

            // Verify header l2_updated bit
            if (out_words[0][4] !== exp_l2u[0]) begin
                $display("MISMATCH [TOP] step=%0d l2_updated exp=%0d got=%0d", step_idx, exp_l2u, out_words[0][4]);
                $fatal(1);
            end
            // Verify Fused L1 latent (words 1..4)
            for (i = 0; i < 4; i = i + 1) begin
                if (out_words[1+i][15:0] !== exp_f[2*i] || out_words[1+i][31:16] !== exp_f[2*i+1]) begin
                    $display("MISMATCH [TOP_FUSED] step=%0d w=%0d exp=%h_%h got=%h",
                             step_idx, i, exp_f[2*i+1], exp_f[2*i], out_words[1+i]);
                    $fatal(1);
                end
            end
            // Verify L1 Rollout step 1 (words 5..8) & step 2 (words 9..12)
            for (i = 0; i < 4; i = i + 1) begin
                if (out_words[5+i][15:0] !== exp_l1a[2*i] || out_words[5+i][31:16] !== exp_l1a[2*i+1]) begin
                    $display("MISMATCH [TOP_L1_R1] step=%0d w=%0d exp=%h_%h got=%h",
                             step_idx, i, exp_l1a[2*i+1], exp_l1a[2*i], out_words[5+i]);
                    $fatal(1);
                end
                if (out_words[9+i][15:0] !== exp_l1b[2*i] || out_words[9+i][31:16] !== exp_l1b[2*i+1]) begin
                    $display("MISMATCH [TOP_L1_R2] step=%0d w=%0d exp=%h_%h got=%h",
                             step_idx, i, exp_l1b[2*i+1], exp_l1b[2*i], out_words[9+i]);
                    $fatal(1);
                end
            end
            // Verify L2 Rollout step 1 (words 21..24) when L2 updated
            if (exp_l2u == 1) begin
                for (i = 0; i < 4; i = i + 1) begin
                    if (out_words[21+i][15:0] !== exp_l2a[2*i] || out_words[21+i][31:16] !== exp_l2a[2*i+1]) begin
                        $display("MISMATCH [TOP_L2_R1] step=%0d w=%0d exp=%h_%h got=%h",
                                 step_idx, i, exp_l2a[2*i+1], exp_l2a[2*i], out_words[21+i]);
                        $fatal(1);
                    end
                end
            end

            axi_read(8'h28, cyc_tot);
            axi_read(8'h2C, cyc_enc);
            axi_read(8'h30, cyc_p1);
            axi_read(8'h34, cyc_l2);
            $display("INFO [TOP] tick=%0d l2_upd=%0d cyc_total=%0d (enc=%0d, l1_pred=%0d, l2_all=%0d)",
                     step_idx, exp_l2u, cyc_tot, cyc_enc, cyc_p1, cyc_l2);
        end
        $fclose(fd);

        $display("PASS: tb_hierarchical_model (3 back-to-back ticks + invalid-frame rejection + AXI4-Lite/Stream, 0 mismatches)");
        $finish;
    end
endmodule
