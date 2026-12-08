set here [file dirname [file normalize [info script]]]
set work [file normalize "$here/../hls_work/attention/f250"]
file mkdir [file dirname $work]
cd [file dirname $work]
set stage [expr {[info exists ::env(SOC_ATTENTION_HLS_STAGE)] ? $::env(SOC_ATTENTION_HLS_STAGE) : "synth"}]
if {$stage ni {synth export}} {error "SOC_ATTENTION_HLS_STAGE must be synth or export"}
if {$stage eq "synth"} {open_project -reset [file tail $work]} else {open_project [file tail $work]}
set_top soc_attention_hw
if {$stage eq "synth"} {
    add_files "$here/attention.cpp" -cflags "-std=c++11 -ffp-contract=off"
    add_files -tb "$here/tb.cpp" -cflags "-std=c++11 -ffp-contract=off -DSOC_ATTN_RTL_SMOKE"
}
if {$stage eq "synth"} {
    open_solution -reset solution -flow_target vivado
} else {
    open_solution solution
}
set_part xczu3eg-sbva484-1-i
create_clock -period 4 -name default
config_compile -unsafe_math_optimizations=false
if {$stage eq "synth"} {
    csim_design
    csynth_design
    puts "ATTENTION HLS SYNTH COMPLETE: $work"
} else {
    cosim_design -rtl verilog -trace_level port
    export_design -format ip_catalog -rtl verilog -vendor soc.org -library hls -version 1.0
    puts "ATTENTION HLS EXPORT COMPLETE: $work"
}
exit
