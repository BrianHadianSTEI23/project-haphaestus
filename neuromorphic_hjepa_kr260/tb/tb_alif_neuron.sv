`timescale 1ns/1ps
// =============================================================================
// tb_alif_neuron.sv
// Self-checking testbench for alif_neuron.sv (Milestone 1).
// Compares every cycle bit-for-bit against datasets/alif_golden_vectors.txt.
// =============================================================================

module tb_alif_neuron;
    logic               clk = 1'b0;
    logic               rst = 1'b1;
    logic               enable = 1'b0;
    logic signed [23:0] input_current = 24'sd0;
    logic        [15:0] beta_u = 16'd57344;
    logic        [15:0] beta_b = 16'd57344;
    logic signed [23:0] v_base = 24'sd65536;
    logic signed [15:0] rho = 16'sd1024;
    logic signed [23:0] membrane_initialization = 24'sd0;
    logic               clear_state = 1'b0;

    logic               spike_out;
    logic signed [23:0] membrane_out;
    logic signed [23:0] adapt_trace_out;
    logic signed [23:0] eff_threshold_out;
    logic               overflow_flag;
    logic               valid_out;

    always #5 clk = ~clk;

    alif_neuron dut (
        .clk                     (clk),
        .rst                     (rst),
        .enable                  (enable),
        .input_current           (input_current),
        .beta_u                  (beta_u),
        .beta_b                  (beta_b),
        .v_base                  (v_base),
        .rho                     (rho),
        .membrane_initialization (membrane_initialization),
        .clear_state             (clear_state),
        .spike_out               (spike_out),
        .membrane_out            (membrane_out),
        .adapt_trace_out         (adapt_trace_out),
        .eff_threshold_out       (eff_threshold_out),
        .overflow_flag           (overflow_flag),
        .valid_out               (valid_out)
    );

    integer fd, rc, cycle_cnt, vec_idx, errors;
    integer v_clear, exp_spk, exp_ovf;
    logic [23:0] v_init, v_curr, v_v0, exp_u, exp_b, exp_vth;
    logic [15:0] v_bu, v_bb, v_rho;

    initial begin
        errors    = 0;
        vec_idx   = 0;
        cycle_cnt = 0;

        @(posedge clk);
        @(posedge clk);
        rst = 1'b0;

        fd = $fopen("datasets/alif_golden_vectors.txt", "r");
        if (fd == 0) begin
            $display("FAIL: Could not open datasets/alif_golden_vectors.txt");
            $finish(1);
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %h %h %h %h %h %h %d %h %h %h %d\n",
                         v_clear, v_init, v_curr, v_bu, v_bb, v_v0, v_rho,
                         exp_spk, exp_u, exp_b, exp_vth, exp_ovf);
            if (rc == 12) begin
                @(negedge clk);
                clear_state             = v_clear[0];
                enable                  = !v_clear[0];
                membrane_initialization = $signed(v_init);
                input_current           = $signed(v_curr);
                beta_u                  = v_bu;
                beta_b                  = v_bb;
                v_base                  = $signed(v_v0);
                rho                     = $signed(v_rho);

                @(posedge clk);
                #1;
                cycle_cnt = cycle_cnt + 1;

                if (spike_out !== exp_spk[0] ||
                    membrane_out !== $signed(exp_u) ||
                    adapt_trace_out !== $signed(exp_b) ||
                    eff_threshold_out !== $signed(exp_vth) ||
                    overflow_flag !== exp_ovf[0]) begin
                    $display("MISMATCH [ALIF] vec=%0d cycle=%0d: exp=(spk=%0d u=%0d b=%0d vth=%0d ovf=%0d) got=(spk=%0d u=%0d b=%0d vth=%0d ovf=%0d)",
                             vec_idx, cycle_cnt, exp_spk, $signed(exp_u), $signed(exp_b), $signed(exp_vth), exp_ovf,
                             spike_out, membrane_out, adapt_trace_out, eff_threshold_out, overflow_flag);
                    errors = errors + 1;
                    $fatal(1, "tb_alif_neuron failed on first mismatch");
                end
                vec_idx = vec_idx + 1;
            end
        end
        $fclose(fd);

        if (errors == 0 && vec_idx > 0) begin
            $display("PASS: tb_alif_neuron (%0d vectors, 0 mismatches, %0d cycles)", vec_idx, cycle_cnt);
        end else begin
            $display("FAIL: tb_alif_neuron (%0d errors)", errors);
            $fatal(1);
        end
        $finish;
    end
endmodule
