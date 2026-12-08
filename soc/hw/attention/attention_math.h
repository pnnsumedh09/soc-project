#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifndef SOC_ATTN_HOST_TEST
#include <hls_math.h>
#include <hls_half.h>
#endif
static inline float attn_float(uint32_t u) { float f; memcpy(&f,&u,4); return f; }
static inline uint32_t attn_bits(float f) { uint32_t u; memcpy(&u,&f,4); return u; }
static inline float attn_half_manual(uint16_t h) {
    uint32_t s=uint32_t(h&0x8000)<<16, e=(h>>10)&31, m=h&1023;
    if (!e) {
        if (!m) return attn_float(s);
        uint32_t w=m<<6,n=0;
        if (!(w&0xff00)) {n+=8;w<<=8;}
        if (!(w&0xf000)) {n+=4;w<<=4;}
        if (!(w&0xc000)) {n+=2;w<<=2;}
        if (!(w&0x8000)) {n+=1;w<<=1;}
        return attn_float(s | (112-n)<<23 | ((w>>5)&1023)<<13);
    }
    return attn_float(s | (e==31 ? 255u : e+112)<<23 | m<<13);
}
static inline uint16_t attn_round_half_manual(float f) {
    uint32_t u=attn_bits(f), sign=(u>>16)&0x8000, e=(u>>23)&255, m=u&0x7fffff;
    if (e==255) return uint16_t(sign|0x7c00|(m?0x200:0));
    if (e>142) return uint16_t(sign|0x7c00);
    if (e<102) return uint16_t(sign);
    if (e<113) {
        m|=0x800000; unsigned shift=126-e;
        uint32_t a=m>>shift, rem=m&((1u<<shift)-1), mid=1u<<(shift-1);
        return uint16_t(sign | (a + (rem>mid || (rem==mid && (a&1)))));
    }
    uint32_t a=((e-112)<<10)|(m>>13), rem=m&8191;
    return uint16_t(sign | (a + (rem>4096 || (rem==4096 && (a&1)))));
}
static inline float attn_half(uint16_t bits) {
#ifndef SOC_ATTN_HOST_TEST
    half value = static_cast<half>(static_cast<short>(bits));
    return static_cast<float>(value);
#else
    return attn_half_manual(bits);
#endif
}
static inline uint16_t attn_round_half(float value) {
#ifndef SOC_ATTN_HOST_TEST
    half rounded = static_cast<half>(value);
    return static_cast<unsigned short>(rounded);
#else
    return attn_round_half_manual(value);
#endif
}
static inline float attn_fma(float a,float b,float c) {
#ifndef SOC_ATTN_HOST_TEST
    return hls::fmaf(a,b,c);
#else
    return fmaf(a,b,c);
#endif
}
static inline float attn_exp(float x) {
#ifndef SOC_ATTN_HOST_TEST
    return hls::expf(x);
#else
    return expf(x);
#endif
}
