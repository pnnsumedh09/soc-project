#ifndef SOC_SWIGLU_H
#define SOC_SWIGLU_H

// Bit 31 of N (register 0x60). M counts physical rows: gate0, up0,
// gate1, up1, ... . Y contains N columns of M/2 FP32 results.
// Legacy IP rejects the tagged N as out of range before accessing memory.
// Bit 30 selects compact 16-row compute-order Q4 weights (N=1 only).
// Older IP rejects this bit before accessing memory.
#define SOC_COMPUTE_ORDER_FLAG 0x40000000u
#define SOC_SWIGLU_FLAG 0x80000000u
#define SOC_SWIGLU_ATOL 1e-5f
#define SOC_SWIGLU_RTOL 2e-5f
#endif
