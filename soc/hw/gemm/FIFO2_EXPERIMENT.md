# Two-row FIFO experiment (Q4 F150)

The unpruned LFM2 fast 4608 model has three FFN GEMV jobs with the same
147,456 compute slots. At 150 MHz their II=1 slot minimum is 0.983 ms.
Board `start_to_done_ns` samples from the validated one-row FIFO bitstream:

| Job | M | NB | Measured |
| --- | ---: | ---: | ---: |
| FFN gate | 4608 | 32 | 1.007 ms |
| FFN up | 4608 | 32 | 1.007 ms |
| FFN down | 1024 | 144 | 1.736 ms |
| Output | 65536 | 32 | 14.058 ms (13.981 ms slot minimum) |

The large excess appears only for the wide FFN-down rows. The loader writes
row-major blocks into eight lane FIFOs while compute consumes one block from
each lane in turn. A depth of 152 holds only one maximum-width row per lane,
leaving little room to prefetch the next group. This branch tests depth 304
for the quant and scale FIFOs. It does not change arithmetic or the AXI
register interface.

Evaluate against the validated F150 bitstream using the same model, CPU clock,
and `SOC_GEMV_TRACE=0` for throughput. Check C/RTL co-simulation, II=1,
Vivado timing and BRAM/DSP use before board deployment. For diagnosis, use
`HW_DONE_OBSERVED start_to_done_ns` on representative FFN jobs. An improvement
should lower FFN-down time toward the 0.983 ms slot minimum without increasing
gate/up or output time. If it does not, restore depth 152 and investigate
memory bursts or stream stalls directly.
