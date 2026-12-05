# Share variant naming and acceptance checks across HLS and Vivado.
set lanes [setting SOC_GEMM_LANES [expr {($bits == 4 && $mhz >= 250) ? 16 : 8}]]
if {$lanes ni {8 16} || ($bits == 8 && $lanes != 8)} {
    error "Use 8 or 16 lanes for Q4, 8 for Q8"
}
if {$lanes != 8} { append tag "_l$lanes" }
if {$bits == 4} { append tag "_sg" }
set pes [setting SOC_GEMM_PES 1]
if {$pes ni {1 2} || ($bits == 8 && $pes != 1)} {
    error "Use 1 or 2 PEs for Q4, 1 for Q8"
}
if {$pes != 1} { append tag "_pe$pes" }
set q4_checker [file join [file dirname [file normalize [info script]]] check_q4.py]
proc check_q4 {reports mhz} {
    puts [exec python3 $::q4_checker $reports $mhz 2>@1]
}
