# =============================================================================
# create_project.tcl
# Create AMD Vivado 2023.2 project & Zynq UltraScale+ MPSoC Block Design
# for Neuromorphic H-JEPA Accelerator on Kria KR260 (xck26-sfvc784-2LV-c).
# =============================================================================

set SCRIPT_DIR [file dirname [info script]]
set ROOT_DIR   [file normalize "${SCRIPT_DIR}/.."]
set PROJ_DIR   "${ROOT_DIR}/build/vivado_hjepa"
set PART_NAME  "xck26-sfvc784-2LV-c"

create_project -force hjepa_kr260 ${PROJ_DIR} -part ${PART_NAME}

# Add SystemVerilog RTL sources (package first)
add_files [list \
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

# Add Weight Memory files
set mem_files [glob -nocomplain "${ROOT_DIR}/parameters/mock_weights/*.mem"]
if {[llength $mem_files] > 0} {
    add_files $mem_files
    foreach f $mem_files {
        set_property file_type {Memory File} [get_files $f]
    }
}

add_files -fileset constrs_1 "${ROOT_DIR}/vivado/constraints.xdc"
set_property top hjepa_snn_top [current_fileset]
update_compile_order -fileset sources_1

puts ">>> Vivado project created at ${PROJ_DIR}"
exit
