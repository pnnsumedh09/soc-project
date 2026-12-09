#include "gemm.h"
#include "soc_swiglu.h"
#include <math.h>
#include "dot_q8_0_core.h"

#ifdef SOC_GEMM_HW_HOST
#include <queue>
namespace hls {
template <typename T>
class stream {
public:
    void write(const T &value) { values.push(value); }
    T read() {
        T value = values.front();
        values.pop();
        return value;
    }
private:
    std::queue<T> values;
};
}
#else
#include <hls_stream.h>
#endif

static bool finite_half(uint16_t h) {
    return (h & 0x7c00u) != 0x7c00u;
}

#if SOC_GEMM_WEIGHT_BITS == 8
static int32_t dot_beat(soc_gemm_word w, soc_gemm_word x) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE
#endif
    int32_t products[16];
    int32_t sums8[8];
    int32_t sums4[4];
    int32_t sums2[2];
#ifndef SOC_GEMM_HW_HOST
#pragma HLS ARRAY_PARTITION variable=products complete
#pragma HLS ARRAY_PARTITION variable=sums8 complete
#pragma HLS ARRAY_PARTITION variable=sums4 complete
#pragma HLS ARRAY_PARTITION variable=sums2 complete
#endif

dot_products:
    for (int j = 0; j < 16; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        uint8_t wb = (uint8_t)(w >> (8 * j));
        uint8_t xb = (uint8_t)(x >> (8 * j));
        int32_t wi = wb < 128 ? (int32_t)wb : (int32_t)wb - 256;
        int32_t xi = xb < 128 ? (int32_t)xb : (int32_t)xb - 256;
        products[j] = wi * xi;
    }
reduce_16_to_8:
    for (int j = 0; j < 8; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        sums8[j] = products[2 * j] + products[2 * j + 1];
    }
reduce_8_to_4:
    for (int j = 0; j < 4; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        sums4[j] = sums8[2 * j] + sums8[2 * j + 1];
    }
reduce_4_to_2:
    for (int j = 0; j < 2; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        sums2[j] = sums4[2 * j] + sums4[2 * j + 1];
    }
    return sums2[0] + sums2[1];
}
#endif

// GGML Q4_0 stores q[0..15] in the low nibbles and q[16..31] in
// the high nibbles. Each unsigned nibble is biased by 8.
#if SOC_GEMM_WEIGHT_BITS == 4
static int32_t dot_q4_0_block(soc_gemm_word w,
                              soc_gemm_word x0,
                              soc_gemm_word x1) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE
#endif
    int32_t products[16];
    int32_t sums8[8];
    int32_t sums4[4];
    int32_t sums2[2];
#ifndef SOC_GEMM_HW_HOST
#pragma HLS ARRAY_PARTITION variable=products complete
#pragma HLS ARRAY_PARTITION variable=sums8 complete
#pragma HLS ARRAY_PARTITION variable=sums4 complete
#pragma HLS ARRAY_PARTITION variable=sums2 complete
#endif

q4_products:
    for (int j = 0; j < 16; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        uint8_t packed = (uint8_t)(w >> (8 * j));
        int32_t w0 = (int32_t)(packed & 0x0fu) - 8;
        int32_t w1 = (int32_t)(packed >> 4) - 8;
        uint8_t x0b = (uint8_t)(x0 >> (8 * j));
        uint8_t x1b = (uint8_t)(x1 >> (8 * j));
        int32_t xv0 = x0b < 128 ? (int32_t)x0b : (int32_t)x0b - 256;
        int32_t xv1 = x1b < 128 ? (int32_t)x1b : (int32_t)x1b - 256;
        products[j] = w0 * xv0 + w1 * xv1;
    }
q4_reduce_16_to_8:
    for (int j = 0; j < 8; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        sums8[j] = products[2 * j] + products[2 * j + 1];
    }
q4_reduce_8_to_4:
    for (int j = 0; j < 4; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        sums4[j] = sums8[2 * j] + sums8[2 * j + 1];
    }
q4_reduce_4_to_2:
    for (int j = 0; j < 2; ++j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
        sums2[j] = sums4[2 * j] + sums4[2 * j + 1];
    }
    return sums2[0] + sums2[1];
}
#endif

static void load_shared_quants(
                 const soc_gemm_word *w_quants,
                 const soc_gemm_word *prefetched_quants,
                 bool prefetch_hit,
                 hls::stream<soc_gemm_word> q0_fifo[SOC_GEMM_HW_N_TILE],
#if SOC_GEMM_WEIGHT_BITS == 8
                 hls::stream<soc_gemm_word> q1_fifo[SOC_GEMM_HW_N_TILE],
#endif
                 uint32_t m,
                 uint32_t nb,
                 uint32_t n, bool compute_order) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#endif
#if SOC_GEMM_WEIGHT_BITS == 4
    if (SOC_GEMM_HW_GEMV_ONLY || compute_order) {
        uint32_t full_blocks = (m / SOC_GEMM_HW_N_TILE) * SOC_GEMM_HW_N_TILE * nb;
        uint32_t first_blocks = prefetch_hit ? SOC_GEMM_HW_PREFETCH_ROWS * nb : 0;
    load_prefetched_quant_blocks:
        for (uint32_t block = 0; block < first_blocks; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            q0_fifo[block & (SOC_GEMM_HW_N_TILE - 1)].write(prefetched_quants[block]);
        }
    load_compute_quant_blocks:
        for (uint32_t block = first_blocks; block < full_blocks; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            q0_fifo[block & (SOC_GEMM_HW_N_TILE - 1)].write(w_quants[block]);
        }
        uint32_t remaining = m % SOC_GEMM_HW_N_TILE;
        uint32_t lane = 0;
    load_compute_quant_tail:
        for (uint32_t block = full_blocks; block < m * nb; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            q0_fifo[lane].write(w_quants[block]);
            ++lane;
            if (lane == remaining) lane = 0;
        }
        return;
    }
#endif
    const bool row_interleaved = SOC_GEMM_HW_GEMV_ONLY || n == 1;
    uint32_t column_tiles =
        row_interleaved ? 1u : (n + SOC_GEMM_HW_N_TILE - 1) /
                                     SOC_GEMM_HW_N_TILE;

load_shared_quant_tiles:
    for (uint32_t tile = 0; tile < column_tiles; ++tile) {
        uint32_t row_lane = 0;
        uint32_t block_in_row = 0;
#if SOC_GEMM_WEIGHT_BITS == 8
        uint32_t beats = 2 * m * nb;
    load_shared_quant_beats:
        for (uint32_t beat = 0; beat < beats; ++beat) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            uint32_t target = row_interleaved ? row_lane : 0u;
            soc_gemm_word value = w_quants[beat];
            if ((beat & 1u) == 0) {
                q0_fifo[target].write(value);
            } else {
                q1_fifo[target].write(value);
                ++block_in_row;
                if (block_in_row == nb) {
                    block_in_row = 0;
                    row_lane = (row_lane + 1) % SOC_GEMM_HW_N_TILE;
                }
            }
        }
#else
        uint32_t blocks = m * nb;
    load_shared_quant_blocks:
        for (uint32_t block = 0; block < blocks; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            uint32_t target = row_interleaved ? row_lane : 0u;
            q0_fifo[target].write(w_quants[block]);
            ++block_in_row;
            if (block_in_row == nb) {
                block_in_row = 0;
                row_lane = (row_lane + 1) % SOC_GEMM_HW_N_TILE;
            }
        }
#endif
    }
}

static void load_shared_scales(
                 const uint16_t *w_scales,
                 const uint16_t *prefetched_scales,
                 bool prefetch_hit,
                 hls::stream<uint16_t> scale_fifo[SOC_GEMM_HW_N_TILE],
                 uint32_t m,
                 uint32_t nb,
                 uint32_t n, bool compute_order) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#endif
#if SOC_GEMM_WEIGHT_BITS == 4
    if (SOC_GEMM_HW_GEMV_ONLY || compute_order) {
        uint32_t full_blocks = (m / SOC_GEMM_HW_N_TILE) * SOC_GEMM_HW_N_TILE * nb;
        uint32_t first_blocks = prefetch_hit ? SOC_GEMM_HW_PREFETCH_ROWS * nb : 0;
    load_prefetched_scale_blocks:
        for (uint32_t block = 0; block < first_blocks; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            scale_fifo[block & (SOC_GEMM_HW_N_TILE - 1)].write(prefetched_scales[block]);
        }
    load_compute_scale_blocks:
        for (uint32_t block = first_blocks; block < full_blocks; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            scale_fifo[block & (SOC_GEMM_HW_N_TILE - 1)].write(w_scales[block]);
        }
        uint32_t remaining = m % SOC_GEMM_HW_N_TILE;
        uint32_t lane = 0;
    load_compute_scale_tail:
        for (uint32_t block = full_blocks; block < m * nb; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            scale_fifo[lane].write(w_scales[block]);
            ++lane;
            if (lane == remaining) lane = 0;
        }
        return;
    }
#endif
    const bool row_interleaved = SOC_GEMM_HW_GEMV_ONLY || n == 1;
    uint32_t column_tiles =
        row_interleaved ? 1u : (n + SOC_GEMM_HW_N_TILE - 1) /
                                     SOC_GEMM_HW_N_TILE;

load_shared_scale_tiles:
    for (uint32_t tile = 0; tile < column_tiles; ++tile) {
        uint32_t row_lane = 0;
        uint32_t block_in_row = 0;
        uint32_t blocks = m * nb;
    load_shared_scale_blocks:
        for (uint32_t block = 0; block < blocks; ++block) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            uint32_t target = row_interleaved ? row_lane : 0u;
            scale_fifo[target].write(w_scales[block]);
            ++block_in_row;
            if (block_in_row == nb) {
                block_in_row = 0;
                row_lane = (row_lane + 1) % SOC_GEMM_HW_N_TILE;
            }
        }
    }
}

static void load_shared_activation_tile(
                 const uint8_t *x_native,
                 soc_gemm_word x_words[SOC_GEMM_HW_X_COLUMNS]
                                       [2 * SOC_GEMM_HW_MAX_NB],
                 float x_scales[SOC_GEMM_HW_X_COLUMNS]
                               [SOC_GEMM_HW_MAX_NB],
                 uint32_t col_base,
                 uint32_t active_columns,
                 uint32_t nb,
                 bool &bad_x_scale) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE
#endif
load_shared_activation_columns:
    for (uint32_t lane = 0; lane < SOC_GEMM_HW_X_COLUMNS; ++lane) {
        if (lane < active_columns) {
            uint32_t x_column_base = (col_base + lane) * nb * 34u;
        load_shared_activation_blocks:
            for (uint32_t b = 0; b < nb; ++b) {
                uint32_t base = x_column_base + b * 34u;
                uint16_t scale = (uint16_t)x_native[base] |
                                 ((uint16_t)x_native[base + 1] << 8);
                bool scale_ok = finite_half(scale);
                if (!scale_ok) {
                    bad_x_scale = true;
                }
                x_scales[lane][b] =
                    scale_ok ? dot_half_to_float(scale) : 0.0f;
                for (uint32_t half = 0; half < 2; ++half) {
                    soc_gemm_word word = 0;
                    // Vitis HLS 2022.2 crashes if this 128-bit OR reduction
                    // is unrolled. Keep the byte pack serial.
                    for (uint32_t j = 0; j < 16; ++j) {
                        word |= soc_gemm_word(
                                    x_native[base + 2 + half * 16 + j])
                                << (8 * j);
                    }
                    x_words[lane][2 * b + half] = word;
                }
            }
        }
    }
}

struct shared_output_packet {
    float value;
    uint32_t index;
    uint8_t valid;
};

static void compute_shared_groups(
                 hls::stream<soc_gemm_word> q0_fifo[SOC_GEMM_HW_N_TILE],
#if SOC_GEMM_WEIGHT_BITS == 8
                 hls::stream<soc_gemm_word> q1_fifo[SOC_GEMM_HW_N_TILE],
#endif
                 hls::stream<uint16_t> scale_fifo[SOC_GEMM_HW_N_TILE],
                 const uint8_t *x_native,
                 hls::stream<shared_output_packet> &output_fifo,
                 uint32_t m,
                 uint32_t nb,
                 uint32_t n,
                 uint32_t &status) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#endif
    soc_gemm_word x_words[SOC_GEMM_HW_X_COLUMNS][2 * SOC_GEMM_HW_MAX_NB];
    float x_scales[SOC_GEMM_HW_X_COLUMNS][SOC_GEMM_HW_MAX_NB];
#ifndef SOC_GEMM_HW_HOST
#if SOC_GEMM_LANES == 16
    // Only one column is read per slot. Bank the two activation beats
    // separately to avoid a 16-way mux across replicated column memories.
#pragma HLS ARRAY_PARTITION variable=x_words cyclic factor=2 dim=2
#else
#pragma HLS ARRAY_PARTITION variable=x_words complete dim=1
#pragma HLS ARRAY_PARTITION variable=x_scales complete dim=1
#endif
#endif

    const bool row_interleaved = SOC_GEMM_HW_GEMV_ONLY || n == 1;
    uint32_t column_tiles =
        row_interleaved ? 1u : (n + SOC_GEMM_HW_N_TILE - 1) /
                                     SOC_GEMM_HW_N_TILE;
    bool bad_x_scale = false;
    bool bad_w_scale = false;
    float accum[SOC_GEMM_HW_N_TILE] = {};
#ifndef SOC_GEMM_HW_HOST
#pragma HLS ARRAY_PARTITION variable=accum complete
#endif

shared_activation_tiles:
    for (uint32_t tile = 0; tile < column_tiles; ++tile) {
        uint32_t col_base = row_interleaved
                                ? 0u
                                : tile * SOC_GEMM_HW_N_TILE;
        uint32_t active_columns = row_interleaved ? 1u : n - col_base;
        if (active_columns > SOC_GEMM_HW_N_TILE) {
            active_columns = SOC_GEMM_HW_N_TILE;
        }
        load_shared_activation_tile(x_native, x_words, x_scales,
                                    col_base, active_columns, nb,
                                    bad_x_scale);

        uint32_t groups_in_tile = row_interleaved
                                      ? (m + SOC_GEMM_HW_N_TILE - 1) /
                                            SOC_GEMM_HW_N_TILE
                                      : m;
        uint32_t total_slots =
            groups_in_tile * nb * SOC_GEMM_HW_N_TILE;
        uint32_t lane = 0;
        uint32_t b = 0;
        uint32_t group = 0;
        soc_gemm_word held_w0 = 0;
#if SOC_GEMM_WEIGHT_BITS == 8
        soc_gemm_word held_w1 = 0;
#endif
        uint16_t held_scale_bits = 0;

    shared_compute_slots:
        for (uint32_t slot = 0; slot < total_slots; ++slot) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            uint32_t row_base = group * SOC_GEMM_HW_N_TILE;
            uint32_t active_lanes = row_interleaved
                                        ? m - row_base
                                        : active_columns;
            if (active_lanes > SOC_GEMM_HW_N_TILE) {
                active_lanes = SOC_GEMM_HW_N_TILE;
            }
            bool active = lane < active_lanes;

            soc_gemm_word selected_w0 = held_w0;
#if SOC_GEMM_WEIGHT_BITS == 8
            soc_gemm_word selected_w1 = held_w1;
#endif
            uint16_t selected_scale_bits = held_scale_bits;

            if (row_interleaved) {
                if (active) {
                    selected_w0 = q0_fifo[lane].read();
#if SOC_GEMM_WEIGHT_BITS == 8
                    selected_w1 = q1_fifo[lane].read();
#endif
                    selected_scale_bits = scale_fifo[lane].read();
                }
            } else {
                if (lane == 0) {
                    held_w0 = q0_fifo[0].read();
#if SOC_GEMM_WEIGHT_BITS == 8
                    held_w1 = q1_fifo[0].read();
#endif
                    held_scale_bits = scale_fifo[0].read();
                }
                selected_w0 = held_w0;
#if SOC_GEMM_WEIGHT_BITS == 8
                selected_w1 = held_w1;
#endif
                selected_scale_bits = held_scale_bits;
            }

            bool scale_ok = !active || finite_half(selected_scale_bits);
            if (active && !scale_ok) {
                bad_w_scale = true;
            }

            // This is the only dot-product call site in the runtime-selected
            // N=1/N>1 schedules. The lane interpretation changes, not the
            // physical multiplier/reduction and FP accumulation pipeline.
            float prev = b == 0 ? 0.0f : accum[0];
            float next = prev;
            if (active && scale_ok) {
                uint32_t x_lane = row_interleaved ? 0u : lane;
#if SOC_GEMM_WEIGHT_BITS == 8
                int32_t sumi =
                    dot_beat(selected_w0, x_words[x_lane][2 * b]) +
                    dot_beat(selected_w1, x_words[x_lane][2 * b + 1]);
#else
                int32_t sumi =
                    dot_q4_0_block(selected_w0,
                                   x_words[x_lane][2 * b],
                                   x_words[x_lane][2 * b + 1]);
#endif
                float w_scale = dot_half_to_float(selected_scale_bits);
                float scale_product = w_scale * x_scales[x_lane][b];
                float term = (float)sumi * scale_product;
                next = prev + term;
            }

            if (b + 1 == nb) {
                shared_output_packet output;
                output.value = next;
                output.index = row_interleaved
                                   ? row_base + lane
                                   : (col_base + lane) * m + group;
                output.valid = active && !bad_x_scale && !bad_w_scale;
                output_fifo.write(output);
            }

            for (uint32_t i = 0; i < SOC_GEMM_HW_N_TILE - 1; ++i) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
                accum[i] = accum[i + 1];
            }
            accum[SOC_GEMM_HW_N_TILE - 1] = next;

            if (lane + 1 == SOC_GEMM_HW_N_TILE) {
                lane = 0;
                if (b + 1 == nb) {
                    b = 0;
                    ++group;
                } else {
                    ++b;
                }
            } else {
                ++lane;
            }
        }
    }

    if (bad_x_scale) {
        status = SOC_GEMM_HW_BAD_X_SCALE;
    } else if (bad_w_scale) {
        status = SOC_GEMM_HW_BAD_W_SCALE;
    }
}

#if SOC_GEMM_WEIGHT_BITS == 4
// N=1 emits adjacent gate/up lanes. N>1 emits a tile of gate columns,
// then the same columns for up. Invalid tail slots also advance the delay.
static void apply_swiglu(hls::stream<shared_output_packet> &input,
                         hls::stream<shared_output_packet> &output,
                         uint32_t packets, bool fused, bool decode) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#endif
    float history[SOC_GEMM_HW_N_TILE] = {};
#ifndef SOC_GEMM_HW_HOST
#pragma HLS ARRAY_PARTITION variable=history complete
#endif
swiglu_packets:
    for (uint32_t i = 0; i < packets; ++i) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
        shared_output_packet p = input.read();
        float gate = (SOC_GEMM_HW_GEMV_ONLY || decode) ? history[0] : history[SOC_GEMM_HW_N_TILE - 1];
        for (int j = SOC_GEMM_HW_N_TILE - 1; j > 0; --j) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS UNROLL
#endif
            history[j] = history[j - 1];
        }
        history[0] = p.value;
        if (fused) {
            p.valid = p.valid && (p.index & 1u);
            p.index >>= 1;
            if (p.valid) {
                // Float exp overflows below -89. Avoid passing huge arguments
                // to the exponential unit on either saturated tail.
                float arg = gate < -89.0f || gate > 20.0f ? 0.0f : -gate;
                float silu = gate / (1.0f + expf(arg));
                if (gate < -89.0f) silu = -0.0f;
                if (gate > 20.0f) silu = gate;
                p.value = silu * p.value;
            }
        }
        output.write(p);
    }
}
#endif

static void write_decode_outputs(
                 hls::stream<shared_output_packet> &output_fifo,
                 float *y, uint32_t m, bool fused) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#endif
decode_output_groups:
    for (uint32_t row_base = 0; row_base < m; row_base += SOC_GEMM_HW_N_TILE) {
        float values[SOC_GEMM_HW_N_TILE];
        bool valid[SOC_GEMM_HW_N_TILE];
        uint32_t rows = m - row_base;
        if (rows > SOC_GEMM_HW_N_TILE) rows = SOC_GEMM_HW_N_TILE;
        uint32_t count = fused ? rows / 2 : rows;
        uint32_t base = fused ? row_base / 2 : row_base;
        bool all_valid = true;
    collect_decode_outputs:
        for (uint32_t lane = 0; lane < SOC_GEMM_HW_N_TILE; ++lane) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            // Drain padded rows and discarded gate packets as well.
            shared_output_packet p = output_fifo.read();
            if (!fused || (lane & 1u)) {
                uint32_t slot = fused ? lane / 2 : lane;
                values[slot] = p.value;
                valid[slot] = p.valid;
                if (lane < rows && !p.valid) all_valid = false;
            }
        }
        if (all_valid) {
        write_decode_burst:
            for (uint32_t i = 0; i < count; ++i) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
                y[base + i] = values[i];
            }
        } else {
            // Preserve untouched outputs when invalid scales suppress a row.
        write_decode_invalid:
            for (uint32_t i = 0; i < count; ++i) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
                if (valid[i]) y[base + i] = values[i];
            }
        }
    }
}

static void write_shared_outputs(
                 hls::stream<shared_output_packet> &output_fifo,
                 float *y,
                 uint32_t packets, uint32_t m, bool fused, bool decode) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#endif
#if SOC_GEMM_HW_GEMV_ONLY
    (void)packets;
    (void)decode;
    write_decode_outputs(output_fifo, y, m, fused);
#else
    if (decode) {
        write_decode_outputs(output_fifo, y, m, fused);
        return;
    }
write_shared_output_packets:
    for (uint32_t i = 0; i < packets; ++i) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
        shared_output_packet output = output_fifo.read();
        if (output.valid) {
            y[output.index] = output.value;
        }
    }
#endif
}

static void run_shared_dataflow(
                 const soc_gemm_word *w_quants,
                 const uint16_t *w_scales,
                 const soc_gemm_word *prefetched_quants,
                 const uint16_t *prefetched_scales,
                 bool prefetch_hit,
                 const uint8_t *x_native,
                 float *y,
                 uint32_t m,
                 uint32_t nb,
                 uint32_t n, bool fused, bool compute_order,
                 uint32_t &status) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INLINE off
#pragma HLS DATAFLOW
#endif
    // One physical FIFO set feeds both schedules. Depth 152 holds one
    // maximum-width row per lane; as compute consumes the current row, the
    // producer refills the released entries with the following row.
    hls::stream<soc_gemm_word> q0_fifo[SOC_GEMM_HW_N_TILE];
#if SOC_GEMM_WEIGHT_BITS == 8
    hls::stream<soc_gemm_word> q1_fifo[SOC_GEMM_HW_N_TILE];
#endif
    hls::stream<uint16_t> scale_fifo[SOC_GEMM_HW_N_TILE];
    hls::stream<shared_output_packet> output_fifo;
#ifndef SOC_GEMM_HW_HOST
#pragma HLS ARRAY_PARTITION variable=q0_fifo complete dim=1
#pragma HLS STREAM variable=q0_fifo depth=152
#if SOC_GEMM_WEIGHT_BITS == 8
#pragma HLS ARRAY_PARTITION variable=q1_fifo complete dim=1
#pragma HLS STREAM variable=q1_fifo depth=152
#endif
#pragma HLS ARRAY_PARTITION variable=scale_fifo complete dim=1
#pragma HLS STREAM variable=scale_fifo depth=152
#pragma HLS STREAM variable=output_fifo depth=16
#endif

    const bool row_interleaved = SOC_GEMM_HW_GEMV_ONLY || n == 1;
    uint32_t column_tiles =
        row_interleaved ? 1u : (n + SOC_GEMM_HW_N_TILE - 1) /
                                     SOC_GEMM_HW_N_TILE;
    uint32_t groups = row_interleaved
                          ? (m + SOC_GEMM_HW_N_TILE - 1) /
                                SOC_GEMM_HW_N_TILE
                          : column_tiles * m;
    uint32_t output_packets = groups * SOC_GEMM_HW_N_TILE;

    load_shared_quants(w_quants, prefetched_quants, prefetch_hit, q0_fifo,
#if SOC_GEMM_WEIGHT_BITS == 8
                       q1_fifo,
#endif
                       m, nb, n, compute_order);
    load_shared_scales(w_scales, prefetched_scales, prefetch_hit,
                       scale_fifo, m, nb, n, compute_order);
    compute_shared_groups(q0_fifo,
#if SOC_GEMM_WEIGHT_BITS == 8
                          q1_fifo,
#endif
                          scale_fifo, x_native, output_fifo,
                          m, nb, n, status);
#if SOC_GEMM_WEIGHT_BITS == 4
    hls::stream<shared_output_packet> final_fifo;
#ifndef SOC_GEMM_HW_HOST
#pragma HLS STREAM variable=final_fifo depth=16
#endif
    apply_swiglu(output_fifo, final_fifo, output_packets, fused, row_interleaved);
    write_shared_outputs(final_fifo, y, output_packets, m, fused, row_interleaved);
#else
    write_shared_outputs(output_fifo, y, output_packets, m, false, row_interleaved);
#endif
}

void soc_gemm_hw(const soc_gemm_word *w_quants,
                 const uint16_t *w_scales,
                 const uint8_t *x_native,
                 float *y,
                 uint32_t m,
                 uint32_t nb,
                 uint32_t n,
                 uint32_t &status,
                 uint32_t command,
                 uint64_t quant_identity,
                 uint64_t scale_identity,
                 uint32_t &prefetch_result) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INTERFACE s_axilite port=w_quants bundle=control offset=0x10
#pragma HLS INTERFACE s_axilite port=w_scales bundle=control offset=0x20
#pragma HLS INTERFACE s_axilite port=x_native bundle=control offset=0x30
#pragma HLS INTERFACE s_axilite port=y bundle=control offset=0x40
#pragma HLS INTERFACE s_axilite port=m bundle=control offset=0x50
#pragma HLS INTERFACE s_axilite port=nb bundle=control offset=0x58
#pragma HLS INTERFACE s_axilite port=n bundle=control offset=0x60
#pragma HLS INTERFACE s_axilite port=status bundle=control offset=0x68
#pragma HLS INTERFACE s_axilite port=command bundle=control offset=0x70
#pragma HLS INTERFACE s_axilite port=quant_identity bundle=control offset=0x78
#pragma HLS INTERFACE s_axilite port=scale_identity bundle=control offset=0x88
#pragma HLS INTERFACE s_axilite port=prefetch_result bundle=control offset=0x98
#endif

    // These arrays and their tag outlive an ap_start transaction. ap_ctrl_hs
    // serializes fill and compute, so a fill cannot overwrite a tile in use.
    static soc_gemm_word tile_quants[SOC_GEMM_HW_PREFETCH_BLOCKS];
    static uint16_t tile_scales[SOC_GEMM_HW_PREFETCH_BLOCKS];
    static bool tile_valid = false;
    static uint64_t tile_quant_identity = 0;
    static uint64_t tile_scale_identity = 0;
    static uint32_t tile_nb = 0;
    static uint32_t tile_layout = 0;
    static uint32_t tile_m = 0;
#ifndef SOC_GEMM_HW_HOST
#pragma HLS BIND_STORAGE variable=tile_quants type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=tile_scales type=ram_1p impl=bram
#endif

    prefetch_result = 0;

    const bool fused = (n & SOC_SWIGLU_FLAG) != 0;
    const bool compute_order = (n & SOC_COMPUTE_ORDER_FLAG) != 0;
    n &= ~(SOC_SWIGLU_FLAG | SOC_COMPUTE_ORDER_FLAG);
    if (SOC_GEMM_HW_GEMV_ONLY && (n != 1 || !compute_order)) {
        status = SOC_GEMM_HW_BAD_SHAPE;
        return;
    }
    if (compute_order && (SOC_GEMM_WEIGHT_BITS != 4 || SOC_GEMM_HW_N_TILE != 16 || n != 1)) {
        status = SOC_GEMM_HW_BAD_SHAPE;
        return;
    }
    if (fused && (SOC_GEMM_WEIGHT_BITS != 4 || (m & 1u) || !m || !n)) {
        status = SOC_GEMM_HW_BAD_SHAPE;
        return;
    }
    status = SOC_GEMM_HW_OK;
    if (m > SOC_GEMM_HW_MAX_M || nb > SOC_GEMM_HW_MAX_NB ||
        n > SOC_GEMM_HW_MAX_N || ((m != 0 && n != 0) && nb == 0)) {
        status = SOC_GEMM_HW_BAD_SHAPE;
        return;
    }
    if (m == 0 || n == 0) {
        return;
    }

    if (command == SOC_GEMM_HW_PREFETCH_FILL) {
        if (n != 1 || !compute_order || m < SOC_GEMM_HW_PREFETCH_ROWS ||
            !quant_identity || !scale_identity) {
            status = SOC_GEMM_HW_BAD_SHAPE;
            return;
        }
        // Clear the old tag before writing either array. The tag becomes
        // visible only after both loaders complete.
        tile_valid = false;
    prefetch_quant_blocks:
        for (uint32_t b = 0; b < SOC_GEMM_HW_PREFETCH_ROWS * nb; ++b) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            tile_quants[b] = w_quants[b];
        }
    prefetch_scale_blocks:
        for (uint32_t b = 0; b < SOC_GEMM_HW_PREFETCH_ROWS * nb; ++b) {
#ifndef SOC_GEMM_HW_HOST
#pragma HLS PIPELINE II=1
#endif
            tile_scales[b] = w_scales[b];
        }
        tile_quant_identity = quant_identity;
        tile_scale_identity = scale_identity;
        tile_nb = nb;
        tile_layout = compute_order;
        tile_m = m;
        tile_valid = true;
        prefetch_result = 2;
        return;
    }
    if (command != SOC_GEMM_HW_PREFETCH_NORMAL &&
        command != SOC_GEMM_HW_PREFETCH_USE) {
        status = SOC_GEMM_HW_BAD_SHAPE;
        return;
    }
    bool prefetch_hit = command == SOC_GEMM_HW_PREFETCH_USE && tile_valid &&
        tile_quant_identity == quant_identity &&
        tile_scale_identity == scale_identity && tile_nb == nb &&
        tile_m == m && tile_layout == (uint32_t)compute_order;
    // A tile can be consumed once. A miss cannot accidentally use a stale tile.
    tile_valid = false;
    prefetch_result = prefetch_hit ? 1 : 0;

    // One DATAFLOW network and one flattened dot-product pipeline serve both
    // schedules. For N=1 the contexts are rows; for N>1 they are columns.
    run_shared_dataflow(w_quants, w_scales, tile_quants, tile_scales,
                        prefetch_hit, x_native, y,
                        m, nb, n, fused, compute_order, status);
}
