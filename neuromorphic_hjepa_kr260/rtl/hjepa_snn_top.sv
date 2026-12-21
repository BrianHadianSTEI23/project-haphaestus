// =============================================================================
// hjepa_snn_top.sv
// Top-Level Neuromorphic H-JEPA Inference Accelerator for AMD Kria KR260
// (Zynq UltraScale+ MPSoC xck26-sfvc784-2LV-c, 100 MHz target clock).
//
// Interfaces:
//   - AXI4-Lite Slave for configuration, status, cycle profiling & param loading
//   - AXI4-Stream Slave for framed RGB + Proprioception + Action packets
//   - AXI4-Stream Master for predicted hierarchical latent rollouts
//   - Discrete status indicators (busy, done, error)
// =============================================================================

module hjepa_snn_top #(
    parameter WDIR = "parameters/mock_weights"
) (
    input  logic        clk,
    input  logic        rst_n,

    // AXI4-Lite Control Interface
    input  logic [7:0]  s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,

    input  logic [7:0]  s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // AXI4-Stream Input Interface
    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    input  logic        s_axis_tlast,
    output logic        s_axis_tready,

    // AXI4-Stream Output Interface
    output logic [31:0] m_axis_tdata,
    output logic        m_axis_tvalid,
    output logic        m_axis_tlast,
    input  logic        m_axis_tready,

    // Discrete Status Indicators
    output logic        status_busy,
    output logic        status_done,
    output logic        status_error
);
    logic rst;
    assign rst = ~rst_n;

    // Control register wires
    logic        reg_start, reg_clear_mem;
    logic [4:0]  reg_t_steps;
    logic [3:0]  reg_horizon, reg_l2_stride;
    logic        reg_readout_mode, reg_enable_l1, reg_enable_l2;
    logic [15:0] reg_leak_factor, reg_alif_beta_u, reg_alif_beta_b;
    logic signed [23:0] reg_threshold, reg_alif_v0;
    logic signed [15:0] reg_alif_rho;
    logic        param_we_unused;
    logic [15:0] param_addr_unused;
    logic signed [15:0] param_data_unused;

    // Core & stream wires
    logic        core_busy, core_done, core_ovf, core_l2_upd;
    logic        frame_ready, frame_error, out_busy;
    logic [11:0] img_rd_addr;
    logic [7:0]  img_rd_data;
    logic [13*16-1:0] proprio_flat;
    logic [3*16-1:0]  action_flat;
    logic [8*16-1:0]  fused_l1_flat;
    logic [4*8*16-1:0] l1_roll_flat, l2_roll_flat;
    logic [31:0] cyc_total, cyc_encoders, cyc_l1_pred, cyc_l2_all;

    // Only start inference when a complete valid frame is buffered and core/output are idle
    logic start_core;
    assign start_core = reg_start && frame_ready && !core_busy && !out_busy;

    axi_control u_axi_ctrl (
        .clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid), .s_axi_rready(s_axi_rready),
        .core_busy(core_busy || out_busy), .core_done(core_done), .core_error(frame_error),
        .core_overflow(core_ovf), .core_l2_updated(core_l2_upd),
        .cyc_total(cyc_total), .cyc_encoders(cyc_encoders), .cyc_l1_pred(cyc_l1_pred), .cyc_l2_all(cyc_l2_all),
        .reg_start_pulse(reg_start), .reg_clear_mem_pulse(reg_clear_mem),
        .reg_t_steps(reg_t_steps), .reg_horizon(reg_horizon), .reg_readout_mode(reg_readout_mode),
        .reg_enable_l1(reg_enable_l1), .reg_enable_l2(reg_enable_l2), .reg_l2_stride(reg_l2_stride),
        .reg_leak_factor(reg_leak_factor), .reg_threshold(reg_threshold),
        .reg_alif_beta_u(reg_alif_beta_u), .reg_alif_beta_b(reg_alif_beta_b),
        .reg_alif_v0(reg_alif_v0), .reg_alif_rho(reg_alif_rho),
        .param_we(param_we_unused), .param_addr(param_addr_unused), .param_data(param_data_unused)
    );

    input_controller u_in_ctrl (
        .clk(clk), .rst(rst), .core_busy(core_busy),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tlast(s_axis_tlast), .s_axis_tready(s_axis_tready),
        .img_rd_addr(img_rd_addr), .img_rd_data(img_rd_data),
        .proprio_out_flat(proprio_flat), .action_out_flat(action_flat),
        .frame_ready(frame_ready), .frame_error(frame_error),
        .consume_frame(core_done)
    );

    hierarchical_model #(.WDIR(WDIR)) u_core (
        .clk(clk), .rst(rst), .clear_memory(reg_clear_mem), .start(start_core),
        .t_steps(reg_t_steps), .horizon(reg_horizon), .readout_mode(reg_readout_mode),
        .enable_l1(reg_enable_l1), .enable_l2(reg_enable_l2), .l2_stride(reg_l2_stride),
        .leak_factor(reg_leak_factor), .threshold(reg_threshold),
        .alif_beta_u(reg_alif_beta_u), .alif_beta_b(reg_alif_beta_b),
        .alif_v0(reg_alif_v0), .alif_rho(reg_alif_rho),
        .img_rd_addr(img_rd_addr), .img_rd_data(img_rd_data),
        .proprio_in_flat(proprio_flat), .action_in_flat(action_flat),
        .fused_latent_l1_flat(fused_l1_flat),
        .l1_rollout_flat(l1_roll_flat), .l2_rollout_flat(l2_roll_flat),
        .l2_updated(core_l2_upd), .overflow_flag(core_ovf),
        .busy(core_busy), .done(core_done),
        .cyc_total(cyc_total), .cyc_encoders(cyc_encoders), .cyc_l1_pred(cyc_l1_pred), .cyc_l2_all(cyc_l2_all)
    );

    output_controller u_out_ctrl (
        .clk(clk), .rst(rst), .capture_en(core_done),
        .horizon(reg_horizon), .l2_updated(core_l2_upd), .overflow_flag(core_ovf),
        .fused_l1_flat(fused_l1_flat), .l1_rollout_flat(l1_roll_flat), .l2_rollout_flat(l2_roll_flat),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tlast(m_axis_tlast), .m_axis_tready(m_axis_tready),
        .busy(out_busy)
    );

    assign status_busy  = core_busy || out_busy;
    assign status_done  = core_done;
    assign status_error = frame_error || core_ovf;
endmodule
