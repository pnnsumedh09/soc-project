# Share variant naming and acceptance checks across HLS and Vivado.
set lanes [setting SOC_GEMM_LANES [expr {($bits == 4 && $mhz >= 250) ? 16 : 8}]]
if {$lanes ni {8 16} || ($bits == 8 && $lanes != 8)} {
    error "Use 8 or 16 lanes for Q4, 8 for Q8"
}
if {$lanes != 8} { append tag "_l$lanes" }
if {$bits == 4} { append tag "_sg" }
if {$bits == 4 && $lanes == 16} { append tag "_co16" }
append tag "_bw"
set gemv_only [setting SOC_GEMM_HW_GEMV_ONLY 0]
if {$gemv_only ni {0 1} || ($gemv_only eq "1" && ($bits != 4 || $lanes != 16))} {
    error "GEMV-only hardware requires Q4_0 and 16 lanes"
}
if {$gemv_only eq "1"} { append tag "_gemvonly" }
set early_prefetch [setting SOC_GEMM_HW_EARLY_PREFETCH 0]
if {$early_prefetch ni {0 1} || ($early_prefetch eq "1" && $gemv_only ne "1")} {
    error "Early prefetch requires GEMV-only Q4 hardware"
}
if {$early_prefetch eq "1"} { append tag "_pf16" }
set q4_checker [file join [file dirname [file normalize [info script]]] check_q4.py]
proc check_q4 {reports mhz} {
    if {$::gemv_only eq "1"} {
        puts [exec python3 $::q4_checker $reports $mhz --gemv-only 2>@1]
    } else {
        puts [exec python3 $::q4_checker $reports $mhz 2>@1]
    }
}
