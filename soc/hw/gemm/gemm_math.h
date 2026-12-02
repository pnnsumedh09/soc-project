#ifndef SOC_HW_GEMM_MATH_H
#define SOC_HW_GEMM_MATH_H

#include <stdint.h>
#include <string.h>

// Exact for a 32-element Q4_0/Q8_0 x Q8_0 integer dot product:
// |sum| <= 32 * 128 * 128 = 2^19, within FP32's 24-bit precision.
// A separate pipelined function lets HLS register the normalization logic
// instead of using the 32-bit sitofp core on the reported critical path.
static float block_sum_to_float(int32_t sum) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#endif
    const bool negative = sum < 0;
    const uint32_t magnitude = negative ? 0u - (uint32_t)sum : (uint32_t)sum;
    uint32_t normalized = magnitude;
    uint32_t exponent = 158; // 127 + bit position 31.
    if ((normalized & 0xffff0000u) == 0) {
        normalized <<= 16;
        exponent -= 16;
    }
    if ((normalized & 0xff000000u) == 0) {
        normalized <<= 8;
        exponent -= 8;
    }
    if ((normalized & 0xf0000000u) == 0) {
        normalized <<= 4;
        exponent -= 4;
    }
    if ((normalized & 0xc0000000u) == 0) {
        normalized <<= 2;
        exponent -= 2;
    }
    if ((normalized & 0x80000000u) == 0) {
        normalized <<= 1;
        exponent -= 1;
    }
    uint32_t bits = magnitude == 0 ? 0u :
        ((uint32_t)negative << 31) | (exponent << 23) |
        ((normalized >> 8) & 0x007fffffu);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

#endif
