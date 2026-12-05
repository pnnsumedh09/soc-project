set here [file dirname [file normalize [info script]]]
set repo_root [file normalize [file join $here ../../..]]

set half_src [file join $repo_root soc/hw/common/dot_q8_0_core.cpp]
set half_inc [file join $repo_root soc/hw/common]
if {![file exists $half_src]} {
    set half_src [file join $repo_root soc/lab3_ref/part3/dot_q8_0_core.cpp]
    set half_inc [file join $repo_root soc/lab3_ref/part3]
}
if {![file exists $half_src]} {
    error "Could not find the verified dot_q8_0_core.cpp half conversion helper"
}

proc setting {name fallback} {
    if {[info exists ::env($name)]} { return $::env($name) }
    return $fallback
}

set stage [setting SOC_GEMM_HW_STAGE csim]
set mhz [setting SOC_GEMM_HW_MHZ 100]
set burst [setting SOC_GEMM_HW_BURST 64]
set outstanding [setting SOC_GEMM_HW_OUTSTANDING 8]
set part [setting SOC_GEMM_HW_PART xczu3eg-sbva484-1-i]
set bits [setting SOC_GEMM_WEIGHT_BITS 8]

if {$stage ni {csim synth cosim export} ||
    ![string is integer -strict $mhz] || $mhz < 100 || $mhz > 350 ||
    $burst ni {1 4 16 64 256} ||
    $bits ni {4 8} ||
    ![string is integer -strict $outstanding] ||
    $outstanding < 1 || $outstanding > 32 ||
    $part ni {xczu3eg-sbva484-1-e xczu3eg-sbva484-1-i}} {
    error "Use stage=csim/synth/cosim/export, bits=4/8, MHz=100..350, burst=1/4/16/64/256, outstanding=1..32, part=-e/-i"
}

set tag "q${bits}_f${mhz}_b${burst}_o${outstanding}"
source "$here/variant.tcl"
set work [file normalize "$here/../hls_work/gemm/$tag"]
file mkdir [file dirname $work]
cd [file dirname $work]

open_project -reset [file tail $work]
set_top soc_gemm_hw
set flags "-std=c++11 -ffp-contract=off -DSOC_GEMM_WEIGHT_BITS=$bits -DSOC_GEMM_LANES=$lanes -DSOC_GEMM_PES=$pes -DSOC_GEMM_BLOCK64=$block64"
set design_flags "$flags -I$half_inc"
add_files "$here/gemm.cpp" -cflags $design_flags
add_files $half_src -cflags $design_flags
add_files -tb "$here/tb.cpp" -cflags $design_flags

open_solution -reset solution -flow_target vivado
set_part $part
create_clock -period [expr {1000.0 / $mhz}] -name default
config_compile -unsafe_math_optimizations=false
config_compile -no_signed_zeros=false
if {$block64} {
    # Both dot units need a scale conversion each cycle.
    set_directive_inline dot_half_to_float
}

# Co-simulation depths cover the largest testbench shape, not the runtime maxima.
set_directive_interface -mode m_axi -offset slave -bundle weights -depth 4864 \
    -max_read_burst_length $burst -num_read_outstanding $outstanding \
    -max_write_burst_length 2 -num_write_outstanding 1 \
    -max_widen_bitwidth 128 soc_gemm_hw w_quants
set_directive_interface -mode m_axi -offset slave -bundle scales -depth 2432 \
    -max_read_burst_length $burst -num_read_outstanding $outstanding \
    -max_write_burst_length 2 -num_write_outstanding 1 \
    -max_widen_bitwidth 128 soc_gemm_hw w_scales
set_directive_interface -mode m_axi -offset slave -bundle activation -depth 41344 \
    -max_read_burst_length 16 -num_read_outstanding 4 \
    -max_write_burst_length 2 -num_write_outstanding 1 \
    -max_widen_bitwidth 32 soc_gemm_hw x_native
set_directive_interface -mode m_axi -offset slave -bundle output -depth 1122 \
    -max_read_burst_length 2 -num_read_outstanding 1 \
    -max_write_burst_length 16 -num_write_outstanding 2 \
    -max_widen_bitwidth 32 soc_gemm_hw y

if {$block64} {
    set_directive_interface -mode m_axi -offset slave -bundle weights_b -depth 4864 \
        -max_read_burst_length $burst -num_read_outstanding $outstanding \
        -max_write_burst_length 2 -num_write_outstanding 1 \
        -max_widen_bitwidth 128 soc_gemm_hw w_quants_hp1
    set_directive_interface -mode m_axi -offset slave -bundle scales_b -depth 2432 \
        -max_read_burst_length $burst -num_read_outstanding $outstanding \
        -max_write_burst_length 2 -num_write_outstanding 1 \
        -max_widen_bitwidth 128 soc_gemm_hw w_scales_b
}

csim_design
if {$stage ne "csim"} {
    csynth_design
    if {$bits == 4} { check_q4 "$work/solution/syn/report" $mhz }
}
if {$stage in {cosim export}} {
    cosim_design -rtl verilog -trace_level port
}
if {$stage eq "export"} {
    export_design -format ip_catalog -rtl verilog \
        -vendor soc.org -library hls -version 1.0
}

puts "Q${bits}_0 GEMM HLS stage $stage completed: $work"
exit
