// =============================================================================
// hierarchy_controller.sv
// Multi-Level Hierarchy Scheduler & Cycle Performance Profiler (Sec 14 & 23).
// Sequences sensory encoders, Level 1 rollout, and stride-gated Level 2
// encoding + rollout, while instrumenting exact cycle counts per stage.
// Structured cleanly so a 3rd hierarchy level (stride=4) plugs in seamlessly.
// =============================================================================

module hierarchy_controller (
    input  logic        clk,
    input  logic        rst,
    input  logic        start,
    input  logic        enable_l1,
    input  logic        enable_l2,
    input  logic [3:0]  horizon,           // 1..4 rollout steps
    input  logic [3:0]  l2_stride,

    // Handshake with datapath engines
    input  logic        vis_done,
    input  logic        pro_done,
    input  logic        act_done,
    input  logic        fus_done,
    input  logic        p1_done,
    input  logic        l2_st_done,
    input  logic        l2_st_sampled,
    input  logic        l2_mac_done,
    input  logic        p2_done,

    output logic        vis_start,
    output logic        pro_start,
    output logic        act_start,
    output logic        fus_start,
    output logic        tm1_commit,
    output logic        tm1_roll_init,
    output logic        tm1_roll_push,
    output logic        p1_start,
    output logic        l2_st_start,
    output logic        l2_mac_start,
    output logic        tm2_commit,
    output logic        tm2_roll_init,
    output logic        tm2_roll_push,
    output logic        p2_start,

    output logic [3:0]  rollout_step_idx,
    output logic [15:0] global_tick,
    output logic        l2_updated_out,
    output logic        busy,
    output logic        done,

    // Cycle instrumentation counters (Section 23)
    output logic [31:0] cyc_total,
    output logic [31:0] cyc_encoders,
    output logic [31:0] cyc_l1_pred,
    output logic [31:0] cyc_l2_all
);
    typedef enum logic [3:0] {
        S_IDLE       = 4'd0,
        S_SENSORY    = 4'd1,
        S_FUSION     = 4'd2,
        S_TM1_COMMIT = 4'd3,
        S_TM1_INIT   = 4'd4,
        S_L1_PRED    = 4'd5,
        S_L1_PUSH    = 4'd6,
        S_L2_ENC     = 4'd7,
        S_TM2_COMMIT = 4'd8,
        S_TM2_INIT   = 4'd9,
        S_L2_PRED    = 4'd10,
        S_L2_PUSH    = 4'd11,
        S_DONE       = 4'd12
    } state_t;

    state_t state;
    logic vis_d_r, pro_d_r, act_d_r;
    logic l2s_d_r, l2m_d_r, l2_samp_r;
    logic [3:0] h_eff, h_cnt;

    assign busy = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            state            <= S_IDLE;
            vis_start        <= 1'b0; pro_start <= 1'b0; act_start <= 1'b0; fus_start <= 1'b0;
            tm1_commit       <= 1'b0; tm1_roll_init <= 1'b0; tm1_roll_push <= 1'b0; p1_start <= 1'b0;
            l2_st_start      <= 1'b0; l2_mac_start <= 1'b0;
            tm2_commit       <= 1'b0; tm2_roll_init <= 1'b0; tm2_roll_push <= 1'b0; p2_start <= 1'b0;
            vis_d_r          <= 1'b0; pro_d_r <= 1'b0; act_d_r <= 1'b0;
            l2s_d_r          <= 1'b0; l2m_d_r <= 1'b0; l2_samp_r <= 1'b0;
            h_eff            <= 4'd1; h_cnt <= 4'd0;
            rollout_step_idx <= 4'd0; global_tick <= 16'd0; l2_updated_out <= 1'b0;
            done             <= 1'b0;
            cyc_total        <= 32'd0; cyc_encoders <= 32'd0; cyc_l1_pred <= 32'd0; cyc_l2_all <= 32'd0;
        end else begin
            // Default single-cycle pulses
            vis_start     <= 1'b0; pro_start <= 1'b0; act_start <= 1'b0; fus_start <= 1'b0;
            tm1_commit    <= 1'b0; tm1_roll_init <= 1'b0; tm1_roll_push <= 1'b0; p1_start <= 1'b0;
            l2_st_start   <= 1'b0; l2_mac_start <= 1'b0;
            tm2_commit    <= 1'b0; tm2_roll_init <= 1'b0; tm2_roll_push <= 1'b0; p2_start <= 1'b0;
            done          <= 1'b0;

            if (state != S_IDLE && state != S_DONE) begin
                cyc_total <= cyc_total + 32'd1;
                if (state == S_SENSORY || state == S_FUSION)
                    cyc_encoders <= cyc_encoders + 32'd1;
                else if (state == S_L1_PRED || state == S_L1_PUSH)
                    cyc_l1_pred <= cyc_l1_pred + 32'd1;
                else if (state == S_L2_ENC || state == S_L2_PRED || state == S_L2_PUSH)
                    cyc_l2_all <= cyc_l2_all + 32'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    h_eff          <= (horizon == 4'd0) ? 4'd1 : horizon;
                    h_cnt          <= 4'd0;
                    vis_d_r        <= 1'b0; pro_d_r <= 1'b0; act_d_r <= 1'b0;
                    l2s_d_r        <= 1'b0; l2m_d_r <= 1'b0; l2_samp_r <= 1'b0;
                    l2_updated_out <= 1'b0;
                    cyc_total      <= 32'd0;
                    cyc_encoders   <= 32'd0;
                    cyc_l1_pred    <= 32'd0;
                    cyc_l2_all     <= 32'd0;
                    // Launch Visual, Proprioceptive, and Primitive Action encoders in parallel!
                    vis_start      <= 1'b1;
                    pro_start      <= 1'b1;
                    act_start      <= 1'b1;
                    state          <= S_SENSORY;
                end

                S_SENSORY: begin
                    if (vis_done) vis_d_r <= 1'b1;
                    if (pro_done) pro_d_r <= 1'b1;
                    if (act_done) act_d_r <= 1'b1;
                    if ((vis_d_r || vis_done) && (pro_d_r || pro_done) && (act_d_r || act_done)) begin
                        fus_start <= 1'b1;
                        state     <= S_FUSION;
                    end
                end

                S_FUSION: if (fus_done) begin
                    tm1_commit <= 1'b1;
                    state      <= S_TM1_COMMIT;
                end

                S_TM1_COMMIT: begin
                    if (enable_l1) begin
                        tm1_roll_init    <= 1'b1;
                        h_cnt            <= 4'd0;
                        rollout_step_idx <= 4'd0;
                        state            <= S_TM1_INIT;
                    end else if (enable_l2) begin
                        l2_st_start <= 1'b1;
                        l2s_d_r     <= 1'b0;
                        l2m_d_r     <= 1'b0;
                        state       <= S_L2_ENC;
                    end else begin
                        state <= S_DONE;
                    end
                end

                S_TM1_INIT: begin
                    p1_start <= 1'b1;
                    state    <= S_L1_PRED;
                end

                S_L1_PRED: if (p1_done) begin
                    if (h_cnt + 4'd1 < h_eff) begin
                        tm1_roll_push    <= 1'b1;
                        h_cnt            <= h_cnt + 4'd1;
                        rollout_step_idx <= h_cnt + 4'd1;
                        state            <= S_L1_PUSH;
                    end else if (enable_l2) begin
                        l2_st_start <= 1'b1;
                        l2s_d_r     <= 1'b0;
                        l2m_d_r     <= 1'b0;
                        state       <= S_L2_ENC;
                    end else begin
                        state <= S_DONE;
                    end
                end

                S_L1_PUSH: begin
                    p1_start <= 1'b1;
                    state    <= S_L1_PRED;
                end

                S_L2_ENC: begin
                    if (l2_st_done) begin
                        l2s_d_r   <= 1'b1;
                        l2_samp_r <= l2_st_sampled;
                        if (l2_st_sampled) begin
                            l2_mac_start <= 1'b1;
                        end else begin
                            // Stride skipped this tick -> done!
                            l2_updated_out <= 1'b0;
                            state          <= S_DONE;
                        end
                    end
                    if (l2_mac_done) l2m_d_r <= 1'b1;
                    if (l2s_d_r && l2_samp_r && (l2m_d_r || l2_mac_done)) begin
                        l2_updated_out <= 1'b1;
                        tm2_commit     <= 1'b1;
                        state          <= S_TM2_COMMIT;
                    end
                end

                S_TM2_COMMIT: begin
                    tm2_roll_init    <= 1'b1;
                    h_cnt            <= 4'd0;
                    rollout_step_idx <= 4'd0;
                    state            <= S_TM2_INIT;
                end

                S_TM2_INIT: begin
                    p2_start <= 1'b1;
                    state    <= S_L2_PRED;
                end

                S_L2_PRED: if (p2_done) begin
                    if (h_cnt + 4'd1 < h_eff) begin
                        tm2_roll_push    <= 1'b1;
                        h_cnt            <= h_cnt + 4'd1;
                        rollout_step_idx <= h_cnt + 4'd1;
                        state            <= S_L2_PUSH;
                    end else begin
                        state <= S_DONE;
                    end
                end

                S_L2_PUSH: begin
                    p2_start <= 1'b1;
                    state    <= S_L2_PRED;
                end

                S_DONE: begin
                    global_tick <= global_tick + 16'd1;
                    done        <= 1'b1;
                    state       <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
