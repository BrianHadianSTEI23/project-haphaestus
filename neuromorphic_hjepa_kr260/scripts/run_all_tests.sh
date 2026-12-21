#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG="build/reports/sim_summary.log"
mkdir -p build/sim build/reports
: > "$LOG"

COMMON="rtl/common/fixed_point_pkg.sv rtl/common/saturating_add.sv rtl/common/fixed_multiplier.sv"
NEURON="rtl/neuron/lif_neuron.sv rtl/neuron/alif_neuron.sv rtl/neuron/neuron_array.sv"
ATTN="rtl/attention/causal_mask.sv rtl/attention/attention_accumulator.sv rtl/attention/spiking_attention.sv"
PRED="rtl/predictor/spiking_mlp.sv rtl/predictor/spiking_residual.sv rtl/predictor/action_modulation.sv rtl/predictor/spiking_predictor.sv"
ENC="rtl/encoder/input_encoder.sv rtl/encoder/spiking_patch_embedding.sv rtl/encoder/spiking_visual_encoder.sv rtl/encoder/proprio_encoder.sv rtl/encoder/primitive_action_encoder.sv rtl/encoder/macro_action_encoder.sv rtl/encoder/latent_fusion.sv"
HIER="rtl/hierarchy/hierarchical_state_encoder.sv rtl/hierarchy/temporal_memory.sv rtl/hierarchy/hierarchy_controller.sv rtl/hierarchy/hierarchical_model.sv"
IFACE="rtl/interface/axi_control.sv rtl/interface/input_controller.sv rtl/interface/output_controller.sv rtl/hjepa_snn_top.sv"

run_tb() {
    local name="$1"; shift
    if iverilog -g2012 -s "$name" -o "build/sim/sim_$name" "$@" 2> "build/sim/${name}_compile.err"; then
        vvp "build/sim/sim_$name" | tee -a "$LOG"
    else
        echo "FAIL: $name (compile error)" | tee -a "$LOG"
        head -n 20 "build/sim/${name}_compile.err"
    fi
}

run_tb tb_lif_neuron $COMMON rtl/neuron/lif_neuron.sv tb/tb_lif_neuron.sv
run_tb tb_alif_neuron $COMMON rtl/neuron/alif_neuron.sv tb/tb_alif_neuron.sv
run_tb tb_spiking_mlp $COMMON rtl/predictor/spiking_mlp.sv tb/tb_spiking_mlp.sv
run_tb tb_spiking_attention $COMMON $ATTN tb/tb_spiking_attention.sv
run_tb tb_proprio_encoder $COMMON rtl/predictor/spiking_mlp.sv rtl/encoder/proprio_encoder.sv tb/tb_proprio_encoder.sv
run_tb tb_action_encoder $COMMON rtl/predictor/spiking_mlp.sv rtl/encoder/primitive_action_encoder.sv rtl/encoder/macro_action_encoder.sv tb/tb_action_encoder.sv
run_tb tb_hierarchical_state_encoder $COMMON rtl/predictor/spiking_mlp.sv rtl/hierarchy/hierarchical_state_encoder.sv tb/tb_hierarchical_state_encoder.sv
run_tb tb_spiking_predictor $COMMON $ATTN rtl/predictor/action_modulation.sv rtl/predictor/spiking_predictor.sv tb/tb_spiking_predictor.sv
run_tb tb_visual_encoder $COMMON $ATTN rtl/predictor/spiking_mlp.sv rtl/encoder/input_encoder.sv rtl/encoder/spiking_patch_embedding.sv rtl/encoder/spiking_visual_encoder.sv tb/tb_visual_encoder.sv
run_tb tb_hierarchical_model $COMMON $NEURON $ATTN $PRED $ENC $HIER $IFACE tb/tb_hierarchical_model.sv
python3 scripts/compare_results.py
