set here [file dirname [file normalize [info script]]]
set work [file normalize "$here/../hls_work/attention/f250"]
file mkdir [file dirname $work]
cd [file dirname $work]
open_project -reset [file tail $work]
set_top soc_attention_hw
add_files "$here/attention.cpp" -cflags "-std=c++11 -ffp-contract=off"
add_files -tb "$here/tb.cpp" -cflags "-std=c++11 -ffp-contract=off"
open_solution -reset solution -flow_target vivado
set_part xczu3eg-sbva484-1-i
create_clock -period 4 -name default
config_compile -unsafe_math_optimizations=false
csim_design
csynth_design
cosim_design -rtl verilog -trace_level port
export_design -format ip_catalog -rtl verilog -vendor soc.org -library hls -version 1.0
puts "ATTENTION HLS EXPORT COMPLETE: $work"
exit
