// =============================================================================
// neuron_array.sv
// Time-multiplexed LIF neuron processing engine (Section 3 & 5).
// Uses ONE shared arithmetic datapath backed by BRAM/distributed RAM for
// membrane state storage across MAX_NEURONS logical neurons, avoiding
// per-neuron physical circuit duplication.
// =============================================================================

module neuron_array #(
    parameter int MAX_NEURONS = 64,
    parameter int ADDR_W      = (MAX_NEURONS <= 2) ? 1 : $clog2(MAX_NEURONS),
    parameter logic signed [23:0] U_MIN = -24'sd8388608,
    parameter logic signed [23:0] U_MAX =  24'sd8388607
) (
    input  logic                    clk,
    input  logic                    rst,
    input  logic                    enable,
    input  logic                    clear_all,
    input  logic [ADDR_W-1:0]       neuron_idx,
    input  logic signed [23:0]      input_current,   // Q8.16
    input  logic        [15:0]      leak_factor,     // UQ0.16
    input  logic signed [23:0]      threshold,       // Q8.16
    output logic                    spike_out,
    output logic signed [23:0]      membrane_out,    // Q8.16
    output logic                    overflow_flag,
    output logic                    valid_out
);
    import fixed_point_pkg::*;

    (* ram_style = "distributed" *)
    logic signed [23:0] mem_state [0:MAX_NEURONS-1];

    logic signed [23:0] u_cur;
    logic signed [23:0] u_dec, u_pre, u_sub, u_next;
    logic ovf_mul, ovf_add, ovf_sub;
    logic spike_comb, ovf_comb;

    integer k;

    always_comb begin
        u_cur = mem_state[neuron_idx];
    end

    fixed_multiplier #(.A_WIDTH(24), .B_WIDTH(16), .B_UNSIGNED(1), .OUT_WIDTH(24), .SHIFT(16))
        u_mul_leak (.a(u_cur), .b(leak_factor), .result(u_dec), .overflow(ovf_mul));

    saturating_add #(.WIDTH(24))
        u_add_curr (.a(u_dec), .b(input_current), .sub(1'b0), .min_val(U_MIN), .max_val(U_MAX), .result(u_pre), .overflow(ovf_add));

    saturating_add #(.WIDTH(24))
        u_sub_th (.a(u_pre), .b(threshold), .sub(1'b1), .min_val(U_MIN), .max_val(U_MAX), .result(u_sub), .overflow(ovf_sub));

    always_comb begin
        spike_comb = (u_pre >= threshold);
        u_next     = spike_comb ? u_sub : u_pre;
        ovf_comb   = ovf_mul | ovf_add | (spike_comb & ovf_sub);
    end

    always_ff @(posedge clk) begin
        if (rst || clear_all) begin
            for (k = 0; k < MAX_NEURONS; k = k + 1) begin
                mem_state[k] <= 24'sd0;
            end
            spike_out     <= 1'b0;
            membrane_out  <= 24'sd0;
            overflow_flag <= 1'b0;
            valid_out     <= 1'b0;
        end else if (enable) begin
            mem_state[neuron_idx] <= u_next;
            spike_out             <= spike_comb;
            membrane_out          <= u_next;
            overflow_flag         <= ovf_comb;
            valid_out             <= 1'b1;
        end else begin
            valid_out             <= 1'b0;
        end
    end
endmodule
