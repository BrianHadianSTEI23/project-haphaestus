// =============================================================================
// temporal_memory.sv
// Hierarchical Temporal Memory Subsystem (Section 14).
// Maintains persistent observed history buffers (latents + actions) per level
// and a separate working rollout buffer so autoregressive rollout NEVER
// overwrites observed-state history before output commitment.
// =============================================================================

module temporal_memory #(
    parameter int CTX_LEN    = 4,
    parameter int LATENT_DIM = 8,
    parameter int ACT_DIM    = 8
) (
    input  logic                               clk,
    input  logic                               rst,
    input  logic                               clear_mem,

    // Commit newly observed (z_t, a_t) into persistent observed history
    input  logic                               commit_obs,
    input  logic [LATENT_DIM*16-1:0]           obs_z_flat,
    input  logic [ACT_DIM*16-1:0]              obs_a_flat,

    // Rollout control (copies observed history into separate working buffer)
    input  logic                               rollout_init,
    input  logic                               rollout_push,
    input  logic [LATENT_DIM*16-1:0]           pred_z_flat,
    input  logic [ACT_DIM*16-1:0]              fut_a_flat,

    // Outputs for predictor consumption (always from working rollout buffer)
    output logic [CTX_LEN*LATENT_DIM*16-1:0]   work_z_ctx_flat,
    output logic [CTX_LEN*ACT_DIM*16-1:0]      work_a_ctx_flat,
    output logic [3:0]                         work_len,
    output logic [3:0]                         obs_len,
    output logic [15:0]                        hier_tick_count
);
    logic [LATENT_DIM*16-1:0] obs_z  [0:CTX_LEN-1];
    logic [ACT_DIM*16-1:0]    obs_a  [0:CTX_LEN-1];
    logic [LATENT_DIM*16-1:0] work_z [0:CTX_LEN-1];
    logic [ACT_DIM*16-1:0]    work_a [0:CTX_LEN-1];

    integer k;

    genvar g;
    generate
        for (g = 0; g < CTX_LEN; g = g + 1) begin : gen_pack
            assign work_z_ctx_flat[g*LATENT_DIM*16 +: LATENT_DIM*16] = work_z[g];
            assign work_a_ctx_flat[g*ACT_DIM*16    +: ACT_DIM*16]    = work_a[g];
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (rst || clear_mem) begin
            obs_len         <= 4'd0;
            work_len        <= 4'd0;
            hier_tick_count <= 16'd0;
            for (k = 0; k < CTX_LEN; k = k + 1) begin
                obs_z[k]  <= '0;
                obs_a[k]  <= '0;
                work_z[k] <= '0;
                work_a[k] <= '0;
            end
        end else begin
            if (commit_obs) begin
                hier_tick_count <= hier_tick_count + 16'd1;
                if (obs_len < CTX_LEN[3:0]) begin
                    obs_z[obs_len] <= obs_z_flat;
                    obs_a[obs_len] <= obs_a_flat;
                    obs_len        <= obs_len + 4'd1;
                end else begin
                    for (k = 0; k < CTX_LEN - 1; k = k + 1) begin
                        obs_z[k] <= obs_z[k + 1];
                        obs_a[k] <= obs_a[k + 1];
                    end
                    obs_z[CTX_LEN - 1] <= obs_z_flat;
                    obs_a[CTX_LEN - 1] <= obs_a_flat;
                end
            end

            if (rollout_init) begin
                // Snapshot observed history into working buffer
                for (k = 0; k < CTX_LEN; k = k + 1) begin
                    work_z[k] <= obs_z[k];
                    work_a[k] <= obs_a[k];
                end
                work_len <= obs_len;
            end else if (rollout_push) begin
                if (work_len < CTX_LEN[3:0]) begin
                    work_z[work_len] <= pred_z_flat;
                    work_a[work_len] <= fut_a_flat;
                    work_len         <= work_len + 4'd1;
                end else begin
                    for (k = 0; k < CTX_LEN - 1; k = k + 1) begin
                        work_z[k] <= work_z[k + 1];
                        work_a[k] <= work_a[k + 1];
                    end
                    work_z[CTX_LEN - 1] <= pred_z_flat;
                    work_a[CTX_LEN - 1] <= fut_a_flat;
                end
            end
        end
    end
endmodule
