// Included by gemm.cpp to reuse the verified dot, activation and SwiGLU helpers.
#ifdef SOC_GEMM_HW_HOST
#include "block64_host_blocks.h"
#else
#include <hls_streamofblocks.h>
#endif

struct block64_pair {
    soc_gemm_word q0, q1;
    uint16_t s0, s1;
};
typedef block64_pair block64_tile[16][16];

// The ports read separate contiguous 16-block halves of each 32-block chunk.
// Both pointers address the same row-major allocation.
template<int Half>
static void load_block64_weights(const soc_gemm_word *weights,
        hls::stream<soc_gemm_word> &out, uint32_t m, uint32_t nb, uint32_t n) {
#pragma HLS INLINE off
    uint32_t rows = n == 1 ? 16 : 1;
    for (uint32_t t = 0; t < (n + 15) / 16; ++t)
        for (uint32_t r = 0; r < m; r += rows)
            for (uint32_t base = 0; base < nb; base += 32)
                for (uint32_t lane = 0; lane < rows && r + lane < m; ++lane) {
                    uint32_t first = base + Half * 16;
                    uint32_t valid = first < nb ? nb - first : 0;
                    if (valid > 16) valid = 16;
                    uint32_t address = (r + lane) * nb + first;
                block64_weight_beats:
                    for (uint32_t j = 0; j < valid; ++j) {
#pragma HLS PIPELINE II=1
                        out.write(weights[address + j]);
                    }
                    for (uint32_t j = valid; j < 16; ++j) {
#pragma HLS PIPELINE II=1
                        out.write(soc_gemm_word(0));
                    }
                }
}

template<int Half>
static void load_block64_scales(const uint16_t *scales,
        hls::stream<uint16_t> &out, uint32_t m, uint32_t nb, uint32_t n) {
#pragma HLS INLINE off
    uint32_t rows = n == 1 ? 16 : 1;
    for (uint32_t t = 0; t < (n + 15) / 16; ++t)
        for (uint32_t r = 0; r < m; r += rows)
            for (uint32_t base = 0; base < nb; base += 32)
                for (uint32_t lane = 0; lane < rows && r + lane < m; ++lane) {
                    uint32_t first = base + Half * 16;
                    uint32_t valid = first < nb ? nb - first : 0;
                    if (valid > 16) valid = 16;
                    uint32_t address = (r + lane) * nb + first;
                block64_scale_beats:
                    for (uint32_t j = 0; j < valid; ++j) {
#pragma HLS PIPELINE II=1
                        out.write(scales[address + j]);
                    }
                    for (uint32_t j = valid; j < 16; ++j) {
#pragma HLS PIPELINE II=1
                        out.write(uint16_t(0));
                    }
                }
}

static void assemble_block64(hls::stream<soc_gemm_word> &q0,
        hls::stream<soc_gemm_word> &q1, hls::stream<uint16_t> &s0,
        hls::stream<uint16_t> &s1, hls::stream_of_blocks<block64_tile> &tiles,
        uint32_t m, uint32_t nb, uint32_t n) {
#pragma HLS INLINE off
    uint32_t rows = n == 1 ? 16 : 1;
    for (uint32_t t = 0; t < (n + 15) / 16; ++t)
        for (uint32_t r = 0; r < m; r += rows)
            for (uint32_t base = 0; base < nb; base += 32) {
                hls::write_lock<block64_tile> tile(tiles);
                for (uint32_t lane = 0; lane < rows && r + lane < m; ++lane) {
                block64_assemble_beats:
                    for (uint32_t j = 0; j < 16; ++j) {
#pragma HLS PIPELINE II=1
                        block64_pair p;
                        p.q0 = q0.read(); p.q1 = q1.read();
                        p.s0 = s0.read(); p.s1 = s1.read();
                        tile[lane][j] = p;
                    }
                }
            }
}

struct block64_terms {
    float term0, term1;
    uint32_t index;
    bool first, last, second, valid;
};

static void compute_block64(hls::stream_of_blocks<block64_tile> &tiles,
        const uint8_t *x_native, hls::stream<block64_terms> &output,
        uint32_t m, uint32_t nb, uint32_t n, uint32_t &status) {
#pragma HLS INLINE off
    soc_gemm_word x_words[16][2 * SOC_GEMM_HW_MAX_NB];
    float x_scales[16][SOC_GEMM_HW_MAX_NB];
#pragma HLS ARRAY_PARTITION variable=x_words cyclic factor=4 dim=2
#pragma HLS ARRAY_PARTITION variable=x_scales cyclic factor=2 dim=2
    bool bad_x = false, bad_w = false;
    const bool decode = n == 1;
    uint32_t rows = decode ? 16 : 1;
    for (uint32_t t = 0; t < (n + 15) / 16; ++t) {
        uint32_t cols = n - 16*t;
        if (cols > 16) cols = 16;
        load_shared_activation_tile(x_native, x_words, x_scales, 16*t, cols, nb, bad_x);
        for (uint32_t r = 0; r < m; r += rows) {
            for (uint32_t base = 0; base < nb; base += 32) {
                hls::read_lock<block64_tile> tile(tiles);
                uint32_t count = nb - base;
                if (count > 32) count = 32;
                uint8_t lane = 0, local_b = 0;
            block64_compute_slots:
                for (uint32_t slot = 0; slot < ((count + 1) / 2) * 16; ++slot) {
// Avoid automatic FRP selection: Vitis 2022.2 crashed during this loop's RTL generation.
#pragma HLS PIPELINE II=1 style=stp
                    uint32_t row = r + (decode ? lane : 0);
                    uint32_t xl = decode ? 0 : lane;
                    bool active = row < m && xl < cols;
                    float terms[2] = {};
#pragma HLS ARRAY_PARTITION variable=terms complete
                block64_dot_units:
                    for (uint32_t u = 0; u < 2; ++u) {
#pragma HLS UNROLL
                        uint32_t b = base + local_b + u;
                        if (active && b < nb) {
                            block64_pair p = tile[decode ? lane : 0][(local_b & 15) + u];
                            soc_gemm_word q = local_b < 16 ? p.q0 : p.q1;
                            uint16_t s = local_b < 16 ? p.s0 : p.s1;
                            bool ok = finite_half(s);
                            if (!ok) bad_w = true;
                            if (ok) {
                                int32_t dot = dot_q4_0_block(q, x_words[xl][2*b], x_words[xl][2*b+1]);
                                float scale = dot_half_to_float(s) * x_scales[xl][b];
                                terms[u] = (float)dot * scale;
                            }
                        }
                    }
                    block64_terms p;
                    p.term0 = terms[0]; p.term1 = terms[1];
                    p.first = base == 0 && local_b == 0;
                    p.last = base + local_b + 2 >= nb;
                    p.second = base + local_b + 1 < nb;
                    p.index = decode ? row : (16*t + lane)*m + row;
                    p.valid = active && !bad_x && !bad_w;
                    output.write(p);
                    if (lane == 15) { lane = 0; local_b += 2; }
                    else ++lane;
                }
            }
        }
    }
    if (bad_x) status = SOC_GEMM_HW_BAD_X_SCALE;
    else if (bad_w) status = SOC_GEMM_HW_BAD_W_SCALE;
}

#ifdef SOC_GEMM_HW_HOST
typedef uint64_t block64_slot_count;
#else
typedef ap_uint<36> block64_slot_count;
#endif

static void accumulate_block64(hls::stream<block64_terms> &input,
        hls::stream<shared_output_group> &output, block64_slot_count slots) {
#pragma HLS INLINE off
    float accum[16] = {};
#pragma HLS ARRAY_PARTITION variable=accum complete
    uint8_t lane = 0;
block64_accumulate_slots:
    for (block64_slot_count slot = 0; slot < slots; ++slot) {
#pragma HLS PIPELINE II=1 style=stp
// Every context is revisited after exactly 16 packets, including inactive tails.
#pragma HLS DEPENDENCE variable=accum inter RAW distance=16 true
        block64_terms p = input.read();
        float prev = p.first ? 0.0f : accum[lane];
        float first_sum = prev + p.term0;
#pragma HLS BIND_OP variable=first_sum op=fadd impl=fulldsp latency=5
        float second_sum = first_sum + p.term1;
#pragma HLS BIND_OP variable=second_sum op=fadd impl=fulldsp latency=5
        float next = p.second ? second_sum : first_sum;
        accum[lane] = next;
        if (p.last) {
            shared_output_group result;
            result.pe[0].value = next;
            result.pe[0].index = p.index;
            result.pe[0].valid = p.valid;
            output.write(result);
        }
        lane = lane == 15 ? 0 : uint8_t(lane + 1);
    }
}

static void run_block64(const soc_gemm_word *q0, const soc_gemm_word *q1,
        const uint16_t *s0, const uint16_t *s1, const uint8_t *x, float *y,
        uint32_t m, uint32_t nb, uint32_t n, bool fused, uint32_t &status) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<soc_gemm_word> w0, w1;
    hls::stream<uint16_t> scales0, scales1;
#pragma HLS STREAM variable=w0 depth=32
#pragma HLS STREAM variable=w1 depth=32
#pragma HLS STREAM variable=scales0 depth=32
#pragma HLS STREAM variable=scales1 depth=32
    hls::stream_of_blocks<block64_tile> tiles;
    hls::stream<block64_terms> terms;
#pragma HLS STREAM variable=terms depth=32
    hls::stream<shared_output_group> output, final_output;
#pragma HLS STREAM variable=output depth=16
#pragma HLS STREAM variable=final_output depth=16
    uint32_t packets = (n == 1 ? (m + 15)/16 : ((n + 15)/16)*m)*16;
    block64_slot_count slots = block64_slot_count(packets) * ((nb + 1) / 2);
#ifdef SOC_GEMM_HW_HOST
    std::thread task0([&] { load_block64_weights<0>(q0, w0, m, nb, n); });
    std::thread task1([&] { load_block64_weights<1>(q1, w1, m, nb, n); });
    std::thread task2([&] { load_block64_scales<0>(s0, scales0, m, nb, n); });
    std::thread task3([&] { load_block64_scales<1>(s1, scales1, m, nb, n); });
    std::thread task4([&] { assemble_block64(w0, w1, scales0, scales1, tiles, m, nb, n); });
    std::thread task5([&] { compute_block64(tiles, x, terms, m, nb, n, status); });
    std::thread accumulator([&] { accumulate_block64(terms, output, slots); });
    std::thread task6([&] { apply_swiglu(output, final_output, packets, fused, n == 1); });
    std::thread task7([&] { write_shared_outputs(final_output, y, packets); });
    task0.join();
    task1.join();
    task2.join();
    task3.join();
    task4.join();
    task5.join();
    accumulator.join();
    task6.join();
    task7.join();
#else
    load_block64_weights<0>(q0, w0, m, nb, n);
    load_block64_weights<1>(q1, w1, m, nb, n);
    load_block64_scales<0>(s0, scales0, m, nb, n);
    load_block64_scales<1>(s1, scales1, m, nb, n);
    assemble_block64(w0, w1, scales0, scales1, tiles, m, nb, n);
    compute_block64(tiles, x, terms, m, nb, n, status);
    accumulate_block64(terms, output, slots);
    apply_swiglu(output, final_output, packets, fused, n == 1);
    write_shared_outputs(final_output, y, packets);
#endif
}

void soc_gemm_hw(const soc_gemm_word *w_quants, const uint16_t *w_scales,
        const uint8_t *x_native, float *y, uint32_t m, uint32_t nb,
        uint32_t n, uint32_t &status, const soc_gemm_word *w_quants_hp1,
        const uint16_t *w_scales_b) {
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INTERFACE s_axilite port=w_quants bundle=control offset=0x10
#pragma HLS INTERFACE s_axilite port=w_scales bundle=control offset=0x20
#pragma HLS INTERFACE s_axilite port=x_native bundle=control offset=0x30
#pragma HLS INTERFACE s_axilite port=y bundle=control offset=0x40
#pragma HLS INTERFACE s_axilite port=m bundle=control offset=0x50
#pragma HLS INTERFACE s_axilite port=nb bundle=control offset=0x58
#pragma HLS INTERFACE s_axilite port=n bundle=control offset=0x60
#pragma HLS INTERFACE s_axilite port=status bundle=control offset=0x68
#pragma HLS INTERFACE s_axilite port=w_quants_hp1 bundle=control offset=0x70
#pragma HLS INTERFACE s_axilite port=w_scales_b bundle=control offset=0x80
    status = SOC_GEMM_HW_BAD_SHAPE;
    if (!(n & SOC_GEMM_BLOCK64_FLAG)) return;
    bool fused = (n & SOC_SWIGLU_FLAG) != 0;
    n &= ~(SOC_SWIGLU_FLAG | SOC_GEMM_BLOCK64_FLAG);
    if (m > SOC_GEMM_HW_MAX_M || nb > SOC_GEMM_HW_MAX_NB || n > SOC_GEMM_HW_MAX_N ||
        (m && n && !nb) || (fused && ((m & 1) || !m || !n))) return;
    status = SOC_GEMM_HW_OK;
    if (!m || !n) return;
    run_block64(w_quants, w_quants_hp1, w_scales, w_scales_b, x_native, y,
                m, nb, n, fused, status);
}
