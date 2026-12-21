// =============================================================================
// axi_control.sv
// AXI4-Lite Slave Configuration, Status, and Parameter Control Interface (Sec 22).
// Register Map documented in docs/register_map.md.
// =============================================================================

module axi_control #(
    parameter int ADDR_W = 8,
    parameter int DATA_W = 32
) (
    input  logic              clk,
    input  logic              rst_n,

    // AXI4-Lite Slave Interface
    input  logic [ADDR_W-1:0] s_axi_awaddr,
    input  logic              s_axi_awvalid,
    output logic              s_axi_awready,
    input  logic [DATA_W-1:0] s_axi_wdata,
    input  logic [3:0]        s_axi_wstrb,
    input  logic              s_axi_wvalid,
    output logic              s_axi_wready,
    output logic [1:0]        s_axi_bresp,
    output logic              s_axi_bvalid,
    input  logic              s_axi_bready,

    input  logic [ADDR_W-1:0] s_axi_araddr,
    input  logic              s_axi_arvalid,
    output logic              s_axi_arready,
    output logic [DATA_W-1:0] s_axi_rdata,
    output logic [1:0]        s_axi_rresp,
    output logic              s_axi_rvalid,
    input  logic              s_axi_rready,

    // Status inputs from core
    input  logic              core_busy,
    input  logic              core_done,
    input  logic              core_error,
    input  logic              core_overflow,
    input  logic              core_l2_updated,
    input  logic [31:0]       cyc_total,
    input  logic [31:0]       cyc_encoders,
    input  logic [31:0]       cyc_l1_pred,
    input  logic [31:0]       cyc_l2_all,

    // Control & configuration outputs
    output logic              reg_start_pulse,
    output logic              reg_clear_mem_pulse,
    output logic [4:0]        reg_t_steps,
    output logic [3:0]        reg_horizon,
    output logic              reg_readout_mode,
    output logic              reg_enable_l1,
    output logic              reg_enable_l2,
    output logic [3:0]        reg_l2_stride,
    output logic [15:0]       reg_leak_factor,
    output logic signed [23:0] reg_threshold,
    output logic [15:0]       reg_alif_beta_u,
    output logic [15:0]       reg_alif_beta_b,
    output logic signed [23:0] reg_alif_v0,
    output logic signed [15:0] reg_alif_rho,

    // Runtime parameter load strobe (for external DDR / PS weight updates)
    output logic              param_we,
    output logic [15:0]       param_addr,
    output logic signed [15:0] param_data
);
    localparam logic [31:0] VERSION_ID = 32'h484A_0100; // "HJ" v1.0

    logic done_sticky;
    logic aw_hs, w_hs;
    logic [ADDR_W-1:0] aw_lat;
    logic [DATA_W-1:0] w_lat;
    logic have_aw, have_w;

    assign s_axi_awready = !have_aw && !s_axi_bvalid;
    assign s_axi_wready  = !have_w  && !s_axi_bvalid;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_arready = !s_axi_rvalid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            have_aw <= 1'b0; have_w <= 1'b0; aw_lat <= '0; w_lat <= '0;
            s_axi_bvalid <= 1'b0; s_axi_rvalid <= 1'b0; s_axi_rdata <= 32'd0;
            done_sticky <= 1'b0;
            reg_start_pulse     <= 1'b0;
            reg_clear_mem_pulse <= 1'b0;
            reg_t_steps         <= 5'd4;
            reg_horizon         <= 4'd2;
            reg_readout_mode    <= 1'b0;
            reg_enable_l1       <= 1'b1;
            reg_enable_l2       <= 1'b1;
            reg_l2_stride       <= 4'd2;
            reg_leak_factor     <= 16'd57344;
            reg_threshold       <= 24'sd32768;
            reg_alif_beta_u     <= 16'd57344;
            reg_alif_beta_b     <= 16'd57344;
            reg_alif_v0         <= 24'sd32768;
            reg_alif_rho        <= 16'sd1024;
            param_we            <= 1'b0;
            param_addr          <= 16'd0;
            param_data          <= 16'sd0;
        end else begin
            reg_start_pulse     <= 1'b0;
            reg_clear_mem_pulse <= 1'b0;
            param_we            <= 1'b0;
            if (core_done) done_sticky <= 1'b1;

            // Capture AXI Write Address & Data
            if (s_axi_awvalid && s_axi_awready) begin
                aw_lat  <= s_axi_awaddr;
                have_aw <= 1'b1;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                w_lat  <= s_axi_wdata;
                have_w <= 1'b1;
            end

            // Commit Write when both address & data arrived
            if (have_aw && have_w && !s_axi_bvalid) begin
                have_aw      <= 1'b0;
                have_w       <= 1'b0;
                s_axi_bvalid <= 1'b1;
                case (aw_lat[7:2])
                    6'h00: begin // CTRL (0x00)
                        if (w_lat[0] && !core_busy) begin
                            reg_start_pulse <= 1'b1;
                            done_sticky     <= 1'b0;
                        end
                        if (w_lat[1]) reg_clear_mem_pulse <= 1'b1;
                        if (w_lat[2]) done_sticky         <= 1'b0;
                    end
                    6'h02: begin // CFG_TIMING (0x08)
                        reg_t_steps      <= w_lat[4:0];
                        reg_horizon      <= w_lat[11:8];
                        reg_readout_mode <= w_lat[16];
                    end
                    6'h03: begin // CFG_HIER (0x0C)
                        reg_enable_l1 <= w_lat[0];
                        reg_enable_l2 <= w_lat[1];
                        reg_l2_stride <= w_lat[11:8];
                    end
                    6'h04: reg_leak_factor <= w_lat[15:0];          // 0x10
                    6'h05: reg_threshold   <= $signed(w_lat[23:0]); // 0x14
                    6'h06: begin                                     // 0x18
                        reg_alif_beta_u <= w_lat[15:0];
                        reg_alif_beta_b <= w_lat[31:16];
                    end
                    6'h07: reg_alif_v0     <= $signed(w_lat[23:0]); // 0x1C
                    6'h08: reg_alif_rho    <= $signed(w_lat[15:0]); // 0x20
                    6'h09: begin                                     // 0x24 PARAM_LOAD
                        param_we   <= 1'b1;
                        param_addr <= w_lat[31:16];
                        param_data <= $signed(w_lat[15:0]);
                    end
                    default: ;
                endcase
            end else if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            // AXI Read
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1'b1;
                case (s_axi_araddr[7:2])
                    6'h00: s_axi_rdata <= 32'd0;
                    6'h01: s_axi_rdata <= {27'd0, core_l2_updated, core_overflow, core_error, done_sticky, core_busy}; // 0x04 STATUS
                    6'h02: s_axi_rdata <= {15'd0, reg_readout_mode, 4'd0, reg_horizon, 3'd0, reg_t_steps};
                    6'h03: s_axi_rdata <= {20'd0, reg_l2_stride, 6'd0, reg_enable_l2, reg_enable_l1};
                    6'h04: s_axi_rdata <= {16'd0, reg_leak_factor};
                    6'h05: s_axi_rdata <= {{8{reg_threshold[23]}}, reg_threshold};
                    6'h06: s_axi_rdata <= {reg_alif_beta_b, reg_alif_beta_u};
                    6'h07: s_axi_rdata <= {{8{reg_alif_v0[23]}}, reg_alif_v0};
                    6'h08: s_axi_rdata <= {{16{reg_alif_rho[15]}}, reg_alif_rho};
                    6'h0A: s_axi_rdata <= cyc_total;    // 0x28
                    6'h0B: s_axi_rdata <= cyc_encoders; // 0x2C
                    6'h0C: s_axi_rdata <= cyc_l1_pred;  // 0x30
                    6'h0D: s_axi_rdata <= cyc_l2_all;   // 0x34
                    6'h0F: s_axi_rdata <= VERSION_ID;   // 0x3C
                    default: s_axi_rdata <= 32'd0;
                endcase
            end else if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
        end
    end
endmodule
