// =============================================================================
// hierarchical_model.sv
// Full Two-Level (Configurable N-Level) Neuromorphic H-JEPA SNN Core.
// Integrates:
//   - Spiking Visual Encoder (32x32x3 -> 64 patches -> 16 ch -> 8-dim latent)
//   - Proprioceptive Encoder (13 -> 16 -> 8)
//   - Multimodal Latent Fusion (16 -> 8)
//   - Primitive Action Encoder (3 -> 8 -> 8)
//   - Macro-Action Encoder (Recurrent ALIF, window K=2, 8 -> 8)
//   - Level 2 Hierarchical State Encoder (stride=2, 8 -> 8 -> 8)
//   - Level 1 & Level 2 Temporal Memories (preserving observed history during rollout)
//   - Level 1 & Level 2 Causal Spiking Predictors (separate weight sets)
//   - Hierarchy Controller with hardware cycle profiling
// Exact bit-for-bit match with reference/hierarchical_model.py.
// =============================================================================

module hierarchical_model #(
    parameter int NUM_LEVELS   = 2,
    parameter int IMG_H        = 32,
    parameter int IMG_W        = 32,
    parameter int IMG_C        = 3,
    parameter int PATCH_P      = 4,
    parameter int VIS_CH       = 16,
    parameter int VIS_LAT_DIM  = 8,
    parameter int PROPRIO_DIM  = 13,
    parameter int PRO_HID_DIM  = 16,
    parameter int PRO_LAT_DIM  = 8,
    parameter int LATENT_DIM   = 8,
    parameter int ACTION_DIM   = 3,
    parameter int ACT_HID_DIM  = 8,
    parameter int ACT_LAT_DIM  = 8,
    parameter int MACRO_K      = 2,
    parameter int CTX_LEN      = 4,
    parameter int D_MODEL      = 8,
    parameter int D_FF         = 16,
    parameter int MAX_HORIZON  = 4,
    parameter WDIR      = "parameters/mock_weights"
) (
    input  logic                        clk,
    input  logic                        rst,
    input  logic                        clear_memory,
    input  logic                        start,

    // Configuration registers
    input  logic [4:0]                  t_steps,
    input  logic [3:0]                  horizon,
    input  logic                        readout_mode,
    input  logic                        enable_l1,
    input  logic                        enable_l2,
    input  logic [3:0]                  l2_stride,
    input  logic [15:0]                 leak_factor,
    input  logic signed [23:0]          threshold,
    input  logic [15:0]                 alif_beta_u,
    input  logic [15:0]                 alif_beta_b,
    input  logic signed [23:0]          alif_v0,
    input  logic signed [15:0]          alif_rho,

    // Input sensory & action data
    output logic [11:0]                 img_rd_addr,
    input  logic [7:0]                  img_rd_data,
    input  logic [PROPRIO_DIM*16-1:0]   proprio_in_flat,
    input  logic [ACTION_DIM*16-1:0]    action_in_flat,

    // Outputs
    output logic [LATENT_DIM*16-1:0]    fused_latent_l1_flat,
    output logic [MAX_HORIZON*LATENT_DIM*16-1:0] l1_rollout_flat,
    output logic [MAX_HORIZON*LATENT_DIM*16-1:0] l2_rollout_flat,
    output logic                        l2_updated,
    output logic                        overflow_flag,
    output logic                        busy,
    output logic                        done,

    // Cycle instrumentation
    output logic [31:0]                 cyc_total,
    output logic [31:0]                 cyc_encoders,
    output logic [31:0]                 cyc_l1_pred,
    output logic [31:0]                 cyc_l2_all
);
    // Interconnect signals
    logic vis_start, pro_start, act_start, fus_start;
    logic vis_done, pro_done, act_done, fus_done;
    logic vis_busy, pro_busy, act_busy, fus_busy;
    logic vis_ovf, pro_ovf, act_ovf, fus_ovf;

    logic [VIS_LAT_DIM*16-1:0]  z_v_flat;
    logic [VIS_CH*16-1:0]       vis_glob_unused;
    logic [PRO_LAT_DIM*16-1:0]  z_p_flat;
    logic [PRO_LAT_DIM*8-1:0]   pro_cnt_unused;
    logic [LATENT_DIM*16-1:0]   z1_flat;
    logic [ACT_LAT_DIM*16-1:0]  a1_flat;
    logic [ACT_LAT_DIM*8-1:0]   act_cnt_unused;

    // Level 1 & Level 2 predictor / temporal memory signals
    logic tm1_commit, tm1_roll_init, tm1_roll_push, p1_start, p1_done, p1_busy, p1_ovf;
    logic [CTX_LEN*LATENT_DIM*16-1:0] tm1_z_ctx;
    logic [CTX_LEN*ACT_LAT_DIM*16-1:0] tm1_a_ctx;
    logic [3:0] tm1_work_len, tm1_obs_len;
    logic [15:0] tm1_tick_unused;
    logic [LATENT_DIM*16-1:0] p1_pred_flat;
    logic [LATENT_DIM*8-1:0]  p1_cnt_unused;

    logic l2_st_start, l2_st_done, l2_st_busy, l2_st_ovf, l2_st_sampled;
    logic l2_mac_start, l2_mac_done, l2_mac_busy, l2_mac_ovf;
    logic [LATENT_DIM*16-1:0]  z2_flat;
    logic [ACT_LAT_DIM*16-1:0] a2_flat;
    logic [ACT_LAT_DIM*8-1:0]  mac_cnt_unused;

    logic tm2_commit, tm2_roll_init, tm2_roll_push, p2_start, p2_done, p2_busy, p2_ovf;
    logic [CTX_LEN*LATENT_DIM*16-1:0] tm2_z_ctx;
    logic [CTX_LEN*ACT_LAT_DIM*16-1:0] tm2_a_ctx;
    logic [3:0] tm2_work_len, tm2_obs_len;
    logic [15:0] tm2_tick_unused;
    logic [LATENT_DIM*16-1:0] p2_pred_flat;
    logic [LATENT_DIM*8-1:0]  p2_cnt_unused;

    logic [3:0]  rollout_step_idx;
    logic [15:0] global_tick;

    // Macro-action sliding buffer (K=2) matching reference/hierarchical_model.py
    logic [ACT_LAT_DIM*16-1:0] macro_hist [0:MACRO_K-1];
    logic [3:0]                macro_count;
    logic [MACRO_K*ACT_LAT_DIM*16-1:0] macro_seq_flat;

    assign macro_seq_flat[0*ACT_LAT_DIM*16 +: ACT_LAT_DIM*16] = (macro_count >= 4'd2) ? macro_hist[0] : macro_hist[1];
    assign macro_seq_flat[1*ACT_LAT_DIM*16 +: ACT_LAT_DIM*16] = macro_hist[1];

    // Rollout output capture buffers
    logic [LATENT_DIM*16-1:0] l1_roll_buf [0:MAX_HORIZON-1];
    logic [LATENT_DIM*16-1:0] l2_roll_buf [0:MAX_HORIZON-1];
    integer k;

    genvar g;
    generate
        for (g = 0; g < MAX_HORIZON; g = g + 1) begin : gen_roll_out
            assign l1_rollout_flat[g*LATENT_DIM*16 +: LATENT_DIM*16] = l1_roll_buf[g];
            assign l2_rollout_flat[g*LATENT_DIM*16 +: LATENT_DIM*16] = l2_roll_buf[g];
        end
    endgenerate

    assign fused_latent_l1_flat = z1_flat;

    // 1. Visual Encoder
    spiking_visual_encoder #(
        .IMG_H(IMG_H), .IMG_W(IMG_W), .IMG_C(IMG_C), .PATCH_P(PATCH_P),
        .VIS_CH(VIS_CH), .LATENT_DIM(VIS_LAT_DIM), .WDIR(WDIR)
    ) u_visual (
        .clk(clk), .rst(rst), .start(vis_start),
        .t_steps(t_steps), .phase(5'd0), .readout_mode(readout_mode),
        .leak_factor(leak_factor), .threshold(threshold),
        .img_rd_addr(img_rd_addr), .img_rd_data(img_rd_data),
        .visual_latent_flat(z_v_flat), .global_readout_flat(vis_glob_unused),
        .overflow_flag(vis_ovf), .busy(vis_busy), .done(vis_done)
    );

    // 2. Proprioceptive Encoder
    proprio_encoder #(
        .PROPRIO_DIM(PROPRIO_DIM), .HIDDEN_DIM(PRO_HID_DIM), .LATENT_DIM(PRO_LAT_DIM),
        .W1_FILE({WDIR, "/proprio_w1.mem"}), .B1_FILE({WDIR, "/proprio_b1.mem"}),
        .W2_FILE({WDIR, "/proprio_w2.mem"}), .B2_FILE({WDIR, "/proprio_b2.mem"})
    ) u_proprio (
        .clk(clk), .rst(rst), .start(pro_start),
        .t_steps(t_steps), .readout_mode(readout_mode),
        .leak_factor(leak_factor), .threshold(threshold),
        .proprio_in_flat(proprio_in_flat),
        .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .proprio_latent_flat(z_p_flat), .spike_cnt_flat(pro_cnt_unused),
        .overflow_flag(pro_ovf), .busy(pro_busy), .done(pro_done)
    );

    // 3. Primitive Action Encoder
    primitive_action_encoder #(
        .ACTION_DIM(ACTION_DIM), .HIDDEN_DIM(ACT_HID_DIM), .LATENT_DIM(ACT_LAT_DIM),
        .W1_FILE({WDIR, "/prim_act_w1.mem"}), .B1_FILE({WDIR, "/prim_act_b1.mem"}),
        .W2_FILE({WDIR, "/prim_act_w2.mem"}), .B2_FILE({WDIR, "/prim_act_b2.mem"})
    ) u_prim_act (
        .clk(clk), .rst(rst), .start(act_start),
        .t_steps(t_steps), .readout_mode(readout_mode),
        .leak_factor(leak_factor), .threshold(threshold),
        .action_in_flat(action_in_flat),
        .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .action_latent_flat(a1_flat), .spike_cnt_flat(act_cnt_unused),
        .overflow_flag(act_ovf), .busy(act_busy), .done(act_done)
    );

    // 4. Multimodal Latent Fusion
    latent_fusion #(
        .VIS_DIM(VIS_LAT_DIM), .PROPRIO_DIM(PRO_LAT_DIM), .LATENT_DIM(LATENT_DIM),
        .W_FILE({WDIR, "/fusion_w.mem"}), .B_FILE({WDIR, "/fusion_b.mem"})
    ) u_fusion (
        .clk(clk), .rst(rst), .start(fus_start),
        .t_steps(t_steps), .readout_mode(readout_mode),
        .leak_factor(leak_factor), .threshold(threshold),
        .z_v_flat(z_v_flat), .z_p_flat(z_p_flat),
        .w_we(1'b0), .w_sel(1'b0), .w_addr(10'd0), .w_data(16'sd0),
        .z_fused_flat(z1_flat), .overflow_flag(fus_ovf), .busy(fus_busy), .done(fus_done)
    );

    // 5. Level 1 Temporal Memory & Causal Predictor
    temporal_memory #(.CTX_LEN(CTX_LEN), .LATENT_DIM(LATENT_DIM), .ACT_DIM(ACT_LAT_DIM)) u_tm_l1 (
        .clk(clk), .rst(rst), .clear_mem(clear_memory),
        .commit_obs(tm1_commit), .obs_z_flat(z1_flat), .obs_a_flat(a1_flat),
        .rollout_init(tm1_roll_init), .rollout_push(tm1_roll_push),
        .pred_z_flat(p1_pred_flat), .fut_a_flat(a1_flat),
        .work_z_ctx_flat(tm1_z_ctx), .work_a_ctx_flat(tm1_a_ctx),
        .work_len(tm1_work_len), .obs_len(tm1_obs_len), .hier_tick_count(tm1_tick_unused)
    );

    spiking_predictor #(
        .MAX_CTX(CTX_LEN), .LATENT_DIM(LATENT_DIM), .ACT_DIM(ACT_LAT_DIM),
        .D_MODEL(D_MODEL), .D_FF(D_FF), .PREFIX({WDIR, "/pred_l1"})
    ) u_pred_l1 (
        .clk(clk), .rst(rst), .start(p1_start),
        .n_tokens(tm1_work_len), .t_steps(t_steps), .readout_mode(readout_mode),
        .action_mod_en(1'b1), .num_heads(3'd1),
        .leak_factor(leak_factor), .threshold(threshold),
        .z_ctx_flat(tm1_z_ctx), .a_ctx_flat(tm1_a_ctx),
        .w_we(1'b0), .w_sel(5'd0), .w_addr(10'd0), .w_data(16'sd0),
        .pred_latent_flat(p1_pred_flat), .spike_cnt_flat(p1_cnt_unused),
        .overflow_flag(p1_ovf), .busy(p1_busy), .done(p1_done)
    );

    // 6. Level 2 State Encoder, Macro-Action Encoder, Temporal Memory & Predictor
    hierarchical_state_encoder #(
        .IN_DIM(LATENT_DIM), .HIDDEN_DIM(LATENT_DIM), .OUT_DIM(LATENT_DIM),
        .W1_FILE({WDIR, "/l2_state_w1.mem"}), .B1_FILE({WDIR, "/l2_state_b1.mem"}),
        .W2_FILE({WDIR, "/l2_state_w2.mem"}), .B2_FILE({WDIR, "/l2_state_b2.mem"})
    ) u_l2_state (
        .clk(clk), .rst(rst), .start(l2_st_start),
        .hier_tick(global_tick), .temporal_stride(l2_stride),
        .t_steps(t_steps), .readout_mode(readout_mode),
        .leak_factor(leak_factor), .threshold(threshold),
        .z_lower_flat(z1_flat),
        .w_we(1'b0), .w_sel(2'd0), .w_addr(12'd0), .w_data(16'sd0),
        .z_upper_flat(z2_flat), .sampled_valid(l2_st_sampled),
        .overflow_flag(l2_st_ovf), .busy(l2_st_busy), .done(l2_st_done)
    );

    macro_action_encoder #(
        .ACT_DIM(ACT_LAT_DIM), .WINDOW_K(MACRO_K),
        .WIN_FILE({WDIR, "/macro_act_win.mem"}),
        .WREC_FILE({WDIR, "/macro_act_wrec.mem"}),
        .B_FILE({WDIR, "/macro_act_b.mem"})
    ) u_macro_act (
        .clk(clk), .rst(rst), .start(l2_mac_start),
        .t_steps(t_steps), .readout_mode(readout_mode),
        .beta_u(alif_beta_u), .beta_b(alif_beta_b), .v_base(alif_v0), .rho(alif_rho),
        .action_seq_flat(macro_seq_flat),
        .w_we(1'b0), .w_sel(2'd0), .w_addr(10'd0), .w_data(16'sd0),
        .macro_latent_flat(a2_flat), .spike_cnt_flat(mac_cnt_unused),
        .overflow_flag(l2_mac_ovf), .busy(l2_mac_busy), .done(l2_mac_done)
    );

    temporal_memory #(.CTX_LEN(CTX_LEN), .LATENT_DIM(LATENT_DIM), .ACT_DIM(ACT_LAT_DIM)) u_tm_l2 (
        .clk(clk), .rst(rst), .clear_mem(clear_memory),
        .commit_obs(tm2_commit), .obs_z_flat(z2_flat), .obs_a_flat(a2_flat),
        .rollout_init(tm2_roll_init), .rollout_push(tm2_roll_push),
        .pred_z_flat(p2_pred_flat), .fut_a_flat(a2_flat),
        .work_z_ctx_flat(tm2_z_ctx), .work_a_ctx_flat(tm2_a_ctx),
        .work_len(tm2_work_len), .obs_len(tm2_obs_len), .hier_tick_count(tm2_tick_unused)
    );

    spiking_predictor #(
        .MAX_CTX(CTX_LEN), .LATENT_DIM(LATENT_DIM), .ACT_DIM(ACT_LAT_DIM),
        .D_MODEL(D_MODEL), .D_FF(D_FF), .PREFIX({WDIR, "/pred_l2"})
    ) u_pred_l2 (
        .clk(clk), .rst(rst), .start(p2_start),
        .n_tokens(tm2_work_len), .t_steps(t_steps), .readout_mode(readout_mode),
        .action_mod_en(1'b1), .num_heads(3'd1),
        .leak_factor(leak_factor), .threshold(threshold),
        .z_ctx_flat(tm2_z_ctx), .a_ctx_flat(tm2_a_ctx),
        .w_we(1'b0), .w_sel(5'd0), .w_addr(10'd0), .w_data(16'sd0),
        .pred_latent_flat(p2_pred_flat), .spike_cnt_flat(p2_cnt_unused),
        .overflow_flag(p2_ovf), .busy(p2_busy), .done(p2_done)
    );

    // 7. Hierarchy Controller
    hierarchy_controller u_ctrl (
        .clk(clk), .rst(rst || clear_memory), .start(start),
        .enable_l1(enable_l1), .enable_l2(enable_l2),
        .horizon(horizon), .l2_stride(l2_stride),
        .vis_done(vis_done), .pro_done(pro_done), .act_done(act_done), .fus_done(fus_done),
        .p1_done(p1_done), .l2_st_done(l2_st_done), .l2_st_sampled(l2_st_sampled),
        .l2_mac_done(l2_mac_done), .p2_done(p2_done),
        .vis_start(vis_start), .pro_start(pro_start), .act_start(act_start), .fus_start(fus_start),
        .tm1_commit(tm1_commit), .tm1_roll_init(tm1_roll_init), .tm1_roll_push(tm1_roll_push), .p1_start(p1_start),
        .l2_st_start(l2_st_start), .l2_mac_start(l2_mac_start),
        .tm2_commit(tm2_commit), .tm2_roll_init(tm2_roll_init), .tm2_roll_push(tm2_roll_push), .p2_start(p2_start),
        .rollout_step_idx(rollout_step_idx), .global_tick(global_tick),
        .l2_updated_out(l2_updated), .busy(busy), .done(done),
        .cyc_total(cyc_total), .cyc_encoders(cyc_encoders), .cyc_l1_pred(cyc_l1_pred), .cyc_l2_all(cyc_l2_all)
    );

    // Capture rollout predictions, macro action history, and sticky overflow flag
    always_ff @(posedge clk) begin
        if (rst || clear_memory) begin
            macro_count   <= 4'd0;
            overflow_flag <= 1'b0;
            for (k = 0; k < MACRO_K; k = k + 1) macro_hist[k] <= '0;
            for (k = 0; k < MAX_HORIZON; k = k + 1) begin
                l1_roll_buf[k] <= '0;
                l2_roll_buf[k] <= '0;
            end
        end else begin
            if (start) overflow_flag <= 1'b0;
            if (vis_ovf | pro_ovf | act_ovf | fus_ovf | p1_ovf | l2_st_ovf | l2_mac_ovf | p2_ovf)
                overflow_flag <= 1'b1;

            if (tm1_commit) begin
                macro_hist[0] <= macro_hist[1];
                macro_hist[1] <= a1_flat;
                if (macro_count < MACRO_K[3:0]) macro_count <= macro_count + 4'd1;
            end

            if (p1_done && (rollout_step_idx < MAX_HORIZON[3:0]))
                l1_roll_buf[rollout_step_idx] <= p1_pred_flat;

            if (p2_done && (rollout_step_idx < MAX_HORIZON[3:0]))
                l2_roll_buf[rollout_step_idx] <= p2_pred_flat;
        end
    end
endmodule
