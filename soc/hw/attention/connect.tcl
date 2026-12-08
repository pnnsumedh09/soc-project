# Called by the GEMM block-design script before validate_bd_design.
create_bd_cell -type ip -vlnv soc.org:hls:soc_attention_hw:1.0 attention_0
set_property CONFIG.NUM_MI {2} [get_bd_cells control_xbar]
connect_bd_intf_net [get_bd_intf_pins control_xbar/M01_AXI] [get_bd_intf_pins attention_0/s_axi_control]
foreach {port xbar segment} {
    keys     weights_xbar    SAXIGP2/HP0_DDR_LOW
    values   scales_xbar     SAXIGP3/HP1_DDR_LOW
    input_r  activation_xbar SAXIGP4/HP2_DDR_LOW
    output_r output_xbar     SAXIGP5/HP3_DDR_LOW
} {
    set_property CONFIG.NUM_SI {2} [get_bd_cells $xbar]
    connect_bd_intf_net [get_bd_intf_pins attention_0/m_axi_$port] [get_bd_intf_pins $xbar/S01_AXI]
    assign_bd_address -offset 0x00000000 -range 2G \
        -target_address_space [get_bd_addr_spaces attention_0/Data_m_axi_$port] \
        [get_bd_addr_segs $ps/$segment] -force
}
connect_bd_net [get_bd_pins $ps/pl_clk0] [get_bd_pins attention_0/ap_clk]
connect_bd_net [get_bd_pins reset_0/peripheral_aresetn] [get_bd_pins attention_0/ap_rst_n]
assign_bd_address -offset 0xA0010000 -range 64K \
    -target_address_space [get_bd_addr_spaces $ps/Data] \
    [get_bd_addr_segs attention_0/s_axi_control/Reg] -force
# Interrupt is disabled in the polling HAL; no PS IRQ is required.
