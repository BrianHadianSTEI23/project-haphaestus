`timescale 1ns/1ps
// =============================================================================
// tb_lif_neuron.sv
// Self-checking testbench for lif_neuron.sv (Milestone 1).
// Compares every cycle bit-for-bit against datasets/lif_golden_vectors.txt.
// =============================================================================

module tb_lif_neuron;
    logic               clk = 1'b0;
    logic               rst = 1'b1;
    logic               enable = 1'b0;
    logic signed [23:0] input_current = 24'sd0;
    logic        [15:0] leak_factor = 16'd57344;
    logic signed [23:0] threshold = 24'sd65536;
    logic signed [23:0] membrane_initialization = 24'sd0;
    logic               clear_state = 1'b0;

    logic               spike_out;
    logic signed [23:0] membrane_out;
    logic               overflow_flag;
    logic               valid_out;

    always #5 clk = ~clk; // 100 MHz

    lif_neuron dut (
        .clk                     (clk),
        .rst                     (rst),
        .enable                  (enable),
        .input_current           (input_current),
        .leak_factor             (leak_factor),
        .threshold               (threshold),
        .membrane_initialization (membrane_initialization),
        .clear_state             (clear_state),
        .spike_out               (spike_out),
        .membrane_out            (membrane_out),
        .overflow_flag           (overflow_flag),
        .valid_out               (valid_out)
    );

    integer fd, rc, cycle_cnt, vec_idx, errors;
    integer v_clear, exp_spk, exp_ovf;
    logic [23:0] v_init, v_curr, v_vth, exp_u;
    logic [15:0] v_leak;

    initial begin
        errors    = 0;
        vec_idx   = 0;
        cycle_cnt = 0;

        @(posedge clk);
        @(posedge clk);
        rst = 1'b0;

        fd = $fopen("datasets/lif_golden_vectors.txt", "r");
        if (fd == 0) begin
            $display("FAIL: Could not open datasets/lif_golden_vectors.txt");
            $finish(1);
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %h %h %h %h %d %h %d\n",
                         v_clear, v_init, v_curr, v_leak, v_vth, exp_spk, exp_u, exp_ovf);
            if (rc == 8) begin
                @(negedge clk);
                clear_state             = v_clear[0];
                enable                  = !v_clear[0];
                membrane_initialization = $signed(v_init);
                input_current           = $signed(v_curr);
                leak_factor             = v_leak;
                threshold               = $signed(v_vth);

                @(posedge clk);
                #1;
                cycle_cnt = cycle_cnt + 1;

                if (spike_out !== exp_spk[0] ||
                    membrane_out !== $signed(exp_u) ||
                    overflow_flag !== exp_ovf[0]) begin
                    $display("MISMATCH [LIF] vec=%0d cycle=%0d: exp=(spk=%0d u=%0d ovf=%0d) got=(spk=%0d u=%0d ovf=%0d)",
                             vec_idx, cycle_cnt, exp_spk, $signed(exp_u), exp_ovf,
                             spike_out, membrane_out, overflow_flag);
                    errors = errors + 1;
                    $fatal(1, "tb_lif_neuron failed on first mismatch");
                end
                vec_idx = vec_idx + 1;
            end
        end
        $fclose(fd);

        if (errors == 0 && vec_idx > 0) begin
            $display("PASS: tb_lif_neuron (%0d vectors, 0 mismatches, %0d cycles)", vec_idx, cycle_cnt);
        end else begin
            $display("FAIL: tb_lif_neuron (%0d errors)", errors);
            $fatal(1);
        end
        $finish;
    end
endmodule
