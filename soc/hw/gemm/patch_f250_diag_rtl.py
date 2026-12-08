"""Add read-only FIFO and AXI counters to the exported F250 HLS IP.

Run after Vitis export and before Vivado imports the IP. The patch fails if
the generated RTL no longer has the expected 2022.2 structure.
"""

import argparse
from pathlib import Path
import re


MAGIC = "32'h46324433"  # F2D3: compute-order/attention counters
FIELDS = [
    "total_cycles", "q_loader_full", "s_loader_full", "q_compute_empty",
    "s_compute_empty", "output_full", "compute_slots", "weights_ar_stall",
    "weights_r_beats", "weights_r_gap", "scales_ar_stall", "scales_r_beats",
    "scales_r_gap", "activation_ar_stall", "activation_r_beats",
    "activation_r_gap", "activation_cycles", "compute_cycles",
]
SIGNALS = ["q_loader_full", "s_loader_full", "q_compute_empty",
           "s_compute_empty", "output_full", "compute_slot",
           "act_start", "act_done", "compute_start", "compute_done"]


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one RTL anchor, found {source.count(old)}: {old[:100]!r}")
    return source.replace(old, new, 1)


def ports(source, names, anchor):
    return once(source, anchor, "".join(f"        diag_{name},\n" for name in names) + anchor)


def declarations(source, names, anchor):
    return once(source, anchor, "".join(f"output diag_{name};\n" for name in names) + anchor)


def fifo_term(source, prefix, index, mode):
    instance = f"{prefix}_{index}_U("
    if source.count(instance) != 1:
        raise ValueError(f"missing FIFO instance {instance}")
    body = source.split(instance, 1)[1].split("\n);", 1)[0]
    def pin(name):
        match = re.search(r"\.%s\((\w+)\)" % name, body)
        if not match:
            raise ValueError(f"missing {name} on {instance}")
        return match.group(1)
    return f"({pin('if_write' if mode == 'write' else 'if_read')} && !{pin('if_full_n' if mode == 'write' else 'if_empty_n')})"


def patch_dataflow(source):
    source = ports(source, SIGNALS, "        ap_continue\n);\n")
    source = declarations(source, SIGNALS, "output   m_axi_weights_AWVALID;\n")
    expressions = {}
    for prefix, short in (("q0_fifo", "q"), ("scale_fifo", "s")):
        for mode, suffix in (("write", "loader_full"), ("read", "compute_empty")):
            expressions[f"{short}_{suffix}"] = " |\n    ".join(
                fifo_term(source, prefix, i, mode) for i in range(16))
    expressions["output_full"] = "(compute_shared_groups_U0_output_fifo_write && !output_fifo_full_n)"
    slot_terms = []
    for i in range(16):
        body = source.split(f"q0_fifo_{i}_U(", 1)[1].split("\n);", 1)[0]
        read = re.search(r"\.if_read\((\w+)\)", body).group(1)
        empty = re.search(r"\.if_empty_n\((\w+)\)", body).group(1)
        slot_terms.append(f"({read} && {empty})")
    expressions["compute_slot"] = " |\n    ".join(slot_terms)
    expressions["act_start"] = "compute_shared_groups_U0_diag_act_start"
    expressions["act_done"] = "compute_shared_groups_U0_diag_act_done"
    expressions["compute_start"] = "compute_shared_groups_U0_diag_compute_start"
    expressions["compute_done"] = "compute_shared_groups_U0_diag_compute_done"
    logic = "\n// F250 diagnostic taps: actual FIFO handshakes, independent of HLS loop stalls.\n"
    logic += "wire compute_shared_groups_U0_diag_act_start;\nwire compute_shared_groups_U0_diag_act_done;\n"
    logic += "wire compute_shared_groups_U0_diag_compute_start;\nwire compute_shared_groups_U0_diag_compute_done;\n"
    for name in SIGNALS:
        logic += f"assign diag_{name} = {expressions[name]};\n"
    source = once(source, "soc_gemm_hw_fifo_w128_d152_A q0_fifo_0_U(", logic + "\nsoc_gemm_hw_fifo_w128_d152_A q0_fifo_0_U(")
    source = once(source, "soc_gemm_hw_compute_shared_groups compute_shared_groups_U0(\n",
                  "soc_gemm_hw_compute_shared_groups compute_shared_groups_U0(\n" +
                  "".join(f"    .diag_{name}(compute_shared_groups_U0_diag_{name}),\n"
                          for name in ("act_start", "act_done", "compute_start", "compute_done")))
    return source


def patch_compute(source):
    names = ("act_start", "act_done", "compute_start", "compute_done")
    header = re.search(r"(module\s+soc_gemm_hw_compute_shared_groups\s*\()(.*?)(\n\);)",
                       source, re.S)
    if not header:
        raise ValueError("missing compute module port list")
    body = header.group(2).rstrip()
    body = body.rstrip(",") + ",\n" + ",\n".join(
        f"        diag_{name}" for name in names)
    replacement = header.group(1) + body + header.group(3) + "\n" + "".join(
        f"output diag_{name};\n" for name in names)
    source = source[:header.start()] + replacement + source[header.end():]
    assignments = {}
    for name, module, signal in (
        ("act_start", "load_shared_activation_blocks", "start"),
        ("act_done", "load_shared_activation_blocks", "done"),
        ("compute_start", "shared_compute_slots", "start"),
        ("compute_done", "shared_compute_slots", "done"),
    ):
        matches = re.findall(r"\b(grp_compute_shared_groups_Pipeline_" + module +
                             r"_fu_\d+_ap_" + signal + r")\b", source)
        if not matches:
            raise ValueError(f"missing {name} in compute module")
        assignments[name] = matches[0]
    taps = "\n".join(f"assign diag_{k} = {v};" for k, v in assignments.items()) + "\n\n"
    anchor = re.search(r"assign\s+grp_compute_shared_groups_Pipeline_\w+_fu_\d+_ap_start\s*=", source)
    if not anchor:
        raise ValueError("missing compute start assignment in compute module")
    return once(source, anchor.group(0), taps + anchor.group(0))


def patch_control(source):
    source = once(source, "    input  wire [31:0]                   status,\n",
                  "    output reg  [4:0]                    diag_select,\n"
                  "    input  wire [31:0]                   diag_data,\n"
                  "    input  wire [31:0]                   status,\n")
    source = once(source, "    ADDR_STATUS_CTRL     = 7'h6c,\n",
                  "    ADDR_STATUS_CTRL     = 7'h6c,\n"
                  "    ADDR_DIAG_SELECT     = 7'h70,\n"
                  "    ADDR_DIAG_DATA       = 7'h74,\n")
    source = once(source, "                ADDR_STATUS_CTRL: begin\n                    rdata[0] <= int_status_ap_vld;\n                end\n",
                  "                ADDR_STATUS_CTRL: begin\n                    rdata[0] <= int_status_ap_vld;\n                end\n"
                  "                ADDR_DIAG_SELECT: rdata <= {27'd0, diag_select};\n"
                  "                ADDR_DIAG_DATA: rdata <= diag_data;\n")
    source = once(source, "//------------------------Register logic-----------------\n",
                  "// Diagnostic selector; counter reads have no effect on datapath.\n"
                  "always @(posedge ACLK) begin\n"
                  "    if (ARESET) diag_select <= 5'd0;\n"
                  "    else if (ACLK_EN && w_hs && waddr == ADDR_DIAG_SELECT && WSTRB[0])\n"
                  "        diag_select <= WDATA[4:0];\n"
                  "end\n\n//------------------------Register logic-----------------\n")
    return source


def patch_top(source):
    instances = re.findall(r"soc_gemm_hw_run_shared_dataflow\s+(\w+)\(", source)
    if len(instances) != 1:
        raise ValueError(f"expected one dataflow instance, found {instances}")
    instance = instances[0]
    anchor = f"soc_gemm_hw_run_shared_dataflow {instance}("
    source = once(source, anchor + "\n",
                  anchor + "\n" +
                  "".join(f"    .diag_{name}(diag_tap_{name}),\n" for name in SIGNALS))
    source = once(source, "control_s_axi_U(\n", "control_s_axi_U(\n"
                  "    .diag_select(diag_select),\n    .diag_data(diag_data),\n")
    events = {
        "q_loader_full": "diag_tap_q_loader_full",
        "s_loader_full": "diag_tap_s_loader_full",
        "q_compute_empty": "diag_tap_q_compute_empty",
        "s_compute_empty": "diag_tap_s_compute_empty",
        "output_full": "diag_tap_output_full",
        "compute_slots": "diag_tap_compute_slot",
    }
    for port, field in (("weights", "weights"), ("scales", "scales"), ("activation", "activation")):
        events[f"{field}_ar_stall"] = f"m_axi_{port}_ARVALID && !m_axi_{port}_ARREADY"
        events[f"{field}_r_beats"] = f"m_axi_{port}_RVALID && m_axi_{port}_RREADY"
        events[f"{field}_r_gap"] = f"diag_pending_{port} != 0 && !m_axi_{port}_RVALID"
    logic = "\n// F250 diagnostic counters. Reset per accepted job; freeze after completion.\n"
    logic += "wire [4:0] diag_select;\nreg [31:0] diag_data;\nreg diag_active;\n"
    for name in SIGNALS:
        logic += f"wire diag_tap_{name};\n"
    for port in ("weights", "scales", "activation"):
        logic += f"reg [31:0] diag_pending_{port};\n"
    for name in FIELDS:
        logic += f"reg [31:0] diag_{name};\n"
    logic += "reg diag_act_busy;\nreg diag_compute_busy;\n"
    logic += "always @(*) begin\n    case (diag_select)\n        5'd0: diag_data = " + MAGIC + ";\n"
    for i, name in enumerate(FIELDS, 1):
        logic += f"        5'd{i}: diag_data = diag_{name};\n"
    logic += "        default: diag_data = 32'd0;\n    endcase\nend\n"
    # HLS asserts ap_ready together with ap_done at job completion. Resetting
    # there erases the job and lets idle cycles accumulate after completion.
    # State 1 with ap_start high is the single cycle that accepts a new job.
    logic += "always @(posedge ap_clk) begin\n    if (ap_rst_n_inv || (ap_CS_fsm_state1 && ap_start)) begin\n"
    logic += "        diag_active <= ap_rst_n_inv ? 1'b0 : 1'b1;\n"
    for name in FIELDS:
        logic += f"        diag_{name} <= 32'd0;\n"
    for port in ("weights", "scales", "activation"):
        logic += f"        diag_pending_{port} <= 32'd0;\n"
    logic += "        diag_act_busy <= 1'b0;\n        diag_compute_busy <= 1'b0;\n"
    logic += "    end else if (diag_active) begin\n"
    logic += "        if (ap_done) diag_active <= 1'b0;\n"
    logic += "        diag_total_cycles <= diag_total_cycles + 1'b1;\n"
    for name, expr in events.items():
        logic += f"        if ({expr}) diag_{name} <= diag_{name} + 1'b1;\n"
    for port in ("weights", "scales", "activation"):
        logic += (f"        diag_pending_{port} <= diag_pending_{port} + "
                  f"((m_axi_{port}_ARVALID && m_axi_{port}_ARREADY) ? "
                  f"({{24'd0, m_axi_{port}_ARLEN}} + 1'b1) : 32'd0) - "
                  f"((m_axi_{port}_RVALID && m_axi_{port}_RREADY) ? 32'd1 : 32'd0);\n")
    logic += "        if (diag_tap_act_start) diag_act_busy <= 1'b1;\n"
    logic += "        if (diag_tap_act_done) diag_act_busy <= 1'b0;\n"
    logic += "        if (diag_tap_compute_start) diag_compute_busy <= 1'b1;\n"
    logic += "        if (diag_tap_compute_done) diag_compute_busy <= 1'b0;\n"
    logic += "        if (diag_act_busy) diag_activation_cycles <= diag_activation_cycles + 1'b1;\n"
    logic += "        if (diag_compute_busy) diag_compute_cycles <= diag_compute_cycles + 1'b1;\n"
    logic += "    end\nend\n\n"
    return once(source, anchor, logic + anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ip", type=Path, help="Vitis solution/impl/ip directory")
    args = parser.parse_args()
    root = args.ip
    changes = {
        "soc_gemm_hw.v": patch_top,
        "soc_gemm_hw_control_s_axi.v": patch_control,
        "soc_gemm_hw_run_shared_dataflow.v": patch_dataflow,
        "soc_gemm_hw_compute_shared_groups.v": patch_compute,
    }
    staged = {}
    for filename, transform in changes.items():
        matches = list(root.rglob(filename))
        if len(matches) != 1:
            raise ValueError(f"expected exactly one {filename} in {root}, found {len(matches)}")
        path = matches[0]
        source = path.read_text()
        if "F250 diagnostic" in source:
            raise ValueError(f"already patched: {path}")
        staged[path] = transform(source)
    # Only write once every structural check has succeeded.
    for path, source in staged.items():
        path.write_text(source)
        print("patched", path)


if __name__ == "__main__":
    main()
