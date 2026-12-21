// =============================================================================
// fixed_multiplier.sv
// Parameterized fixed-point multiplier with explicit sign extension,
// round-half-toward-+inf shift, and saturation to output width.
// Uses DSP48E2 slices selectively on Zynq UltraScale+.
// =============================================================================

module fixed_multiplier #(
    parameter int A_WIDTH    = 24,
    parameter int B_WIDTH    = 16,
    parameter int B_UNSIGNED = 1,
    parameter int OUT_WIDTH  = 24,
    parameter int SHIFT      = 16
) (
    input  logic signed [A_WIDTH-1:0]   a,
    input  logic        [B_WIDTH-1:0]   b,
    output logic signed [OUT_WIDTH-1:0] result,
    output logic                        overflow
);
    localparam int PROD_W = A_WIDTH + B_WIDTH + 2;
    localparam logic signed [PROD_W-1:0] ROUND_CONST = (SHIFT > 0) ? (64'sd1 <<< (SHIFT - 1)) : 64'sd0;
    localparam logic signed [PROD_W-1:0] OUT_MAX = (64'sd1 <<< (OUT_WIDTH - 1)) - 64'sd1;
    localparam logic signed [PROD_W-1:0] OUT_MIN = -(64'sd1 <<< (OUT_WIDTH - 1));

    logic signed [PROD_W-1:0] a_ext;
    logic signed [PROD_W-1:0] b_ext;
    logic signed [PROD_W-1:0] prod;
    logic signed [PROD_W-1:0] shifted;

    always @(*) begin
        a_ext = {{(PROD_W-A_WIDTH){a[A_WIDTH-1]}}, a};
        if (B_UNSIGNED != 0) begin
            b_ext = {{(PROD_W-B_WIDTH){1'b0}}, b};
        end else begin
            b_ext = {{(PROD_W-B_WIDTH){b[B_WIDTH-1]}}, b};
        end

        prod = a_ext * b_ext;
        if (SHIFT > 0) begin
            shifted = (prod + ROUND_CONST) >>> SHIFT;
        end else begin
            shifted = prod;
        end

        if (shifted > OUT_MAX) begin
            result   = OUT_MAX[OUT_WIDTH-1:0];
            overflow = 1'b1;
        end else if (shifted < OUT_MIN) begin
            result   = OUT_MIN[OUT_WIDTH-1:0];
            overflow = 1'b1;
        end else begin
            result   = shifted[OUT_WIDTH-1:0];
            overflow = 1'b0;
        end
    end
endmodule
