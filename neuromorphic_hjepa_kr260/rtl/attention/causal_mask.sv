// =============================================================================
// causal_mask.sv
// Hardware causal attention mask (Section 7.3 & 13.3).
// Guarantees attention never accesses future tokens (j > i) when causal_en=1.
// =============================================================================

module causal_mask #(
    parameter int IDX_W = 8
) (
    input  logic             causal_en,
    input  logic [IDX_W-1:0] query_idx,
    input  logic [IDX_W-1:0] key_idx,
    output logic             mask_allow
);
    always @(*) begin
        mask_allow = (!causal_en) || (key_idx <= query_idx);
    end
endmodule
