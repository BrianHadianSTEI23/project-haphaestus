# =============================================================================
# constraints.xdc
# Timing constraints for AMD Kria KR260 (xck26-sfvc784-2LV-c), 100 MHz target.
# =============================================================================

create_clock -period 10.000 -name clk [get_ports clk]
set_input_delay  -clock clk -max 2.000 [all_inputs]
set_output_delay -clock clk -max 2.000 [all_outputs]
