// =============================================================================
// saturating_add.sv
// Parameterized signed saturating adder/subtractor with configurable bounds.
// Zero implicit truncation; explicit sign-extension and overflow reporting.
// =============================================================================

module saturating_add #(
    parameter int WIDTH = 24
) (
    input  logic signed [WIDTH-1:0] a,
    input  logic signed [WIDTH-1:0] b,
    input  logic                    sub,       // 0: a + b, 1: a - b
    input  logic signed [WIDTH-1:0] min_val,
    input  logic signed [WIDTH-1:0] max_val,
    output logic signed [WIDTH-1:0] result,
    output logic                    overflow
);
    logic signed [WIDTH:0] a_ext;
    logic signed [WIDTH:0] b_ext;
    logic signed [WIDTH:0] sum_ext;
    logic signed [WIDTH:0] min_ext;
    logic signed [WIDTH:0] max_ext;

    always @(*) begin
        a_ext   = {a[WIDTH-1], a};
        b_ext   = {b[WIDTH-1], b};
        min_ext = {min_val[WIDTH-1], min_val};
        max_ext = {max_val[WIDTH-1], max_val};
        sum_ext = sub ? (a_ext - b_ext) : (a_ext + b_ext);

        if (sum_ext > max_ext) begin
            result   = max_val;
            overflow = 1'b1;
        end else if (sum_ext < min_ext) begin
            result   = min_val;
            overflow = 1'b1;
        end else begin
            result   = sum_ext[WIDTH-1:0];
            overflow = 1'b0;
        end
    end
endmodule
