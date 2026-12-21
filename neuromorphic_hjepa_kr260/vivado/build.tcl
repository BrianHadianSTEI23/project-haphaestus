# =============================================================================
# build.tcl
# Out-of-Context Synthesis + Utilization + Timing + Power Reporting for
# Neuromorphic H-JEPA Accelerator on AMD Kria KR260 (xck26-sfvc784-2LV-c).
# =============================================================================

set SCRIPT_DIR [file dirname [info script]]
set ROOT_DIR   [file normalize "${SCRIPT_DIR}/.."]
set PART_NAME  "xck26-sfvc784-2LV-c"
set RPT_DIR    "${ROOT_DIR}/build/reports"
file mkdir ${RPT_DIR}

# Run from ROOT_DIR so relative $readmemh paths resolve cleanly
cd ${ROOT_DIR}
set_param general.maxThreads 2

create_project -in_memory -part ${PART_NAME}

read_verilog -sv [list \
    "${ROOT_DIR}/rtl/common/fixed_point_pkg.sv" \
    "${ROOT_DIR}/rtl/common/saturating_add.sv" \
    "${ROOT_DIR}/rtl/common/fixed_multiplier.sv" \
    "${ROOT_DIR}/rtl/neuron/lif_neuron.sv" \
    "${ROOT_DIR}/rtl/neuron/alif_neuron.sv" \
    "${ROOT_DIR}/rtl/neuron/neuron_array.sv" \
    "${ROOT_DIR}/rtl/encoder/input_encoder.sv" \
    "${ROOT_DIR}/rtl/encoder/spiking_patch_embedding.sv" \
    "${ROOT_DIR}/rtl/encoder/spiking_visual_encoder.sv" \
    "${ROOT_DIR}/rtl/encoder/proprio_encoder.sv" \
    "${ROOT_DIR}/rtl/encoder/primitive_action_encoder.sv" \
    "${ROOT_DIR}/rtl/encoder/macro_action_encoder.sv" \
    "${ROOT_DIR}/rtl/encoder/latent_fusion.sv" \
    "${ROOT_DIR}/rtl/attention/causal_mask.sv" \
    "${ROOT_DIR}/rtl/attention/attention_accumulator.sv" \
    "${ROOT_DIR}/rtl/attention/spiking_attention.sv" \
    "${ROOT_DIR}/rtl/predictor/spiking_mlp.sv" \
    "${ROOT_DIR}/rtl/predictor/spiking_residual.sv" \
    "${ROOT_DIR}/rtl/predictor/action_modulation.sv" \
    "${ROOT_DIR}/rtl/predictor/spiking_predictor.sv" \
    "${ROOT_DIR}/rtl/hierarchy/hierarchical_state_encoder.sv" \
    "${ROOT_DIR}/rtl/hierarchy/temporal_memory.sv" \
    "${ROOT_DIR}/rtl/hierarchy/hierarchy_controller.sv" \
    "${ROOT_DIR}/rtl/hierarchy/hierarchical_model.sv" \
    "${ROOT_DIR}/rtl/interface/axi_control.sv" \
    "${ROOT_DIR}/rtl/interface/input_controller.sv" \
    "${ROOT_DIR}/rtl/interface/output_controller.sv" \
    "${ROOT_DIR}/rtl/hjepa_snn_top.sv" \
]

read_xdc "${ROOT_DIR}/vivado/constraints.xdc"

puts ">>> Synthesizing hjepa_snn_top for ${PART_NAME} @ 100 MHz (OOC)..."
synth_design -top hjepa_snn_top -part ${PART_NAME} -mode out_of_context

report_utilization              -file "${RPT_DIR}/utilization_synth.rpt"
report_utilization -hierarchical -file "${RPT_DIR}/utilization_hier.rpt"
report_timing_summary           -file "${RPT_DIR}/timing_synth.rpt"
report_power                    -file "${RPT_DIR}/power_synth.rpt"
write_checkpoint -force         "${RPT_DIR}/hjepa_snn_top_synth.dcp"

puts ">>> Synthesis & Reports Complete in ${RPT_DIR}"
exit
