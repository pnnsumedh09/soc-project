#include "../hw/gemm/gemm.cpp"
#include <cstdio>
#include <cstring>
#include <vector>

// Compare the buffered writer with the original indexed packet writes.
static bool check(uint32_t m, bool fused, bool decode, unsigned invalid) {
    const uint32_t lanes = SOC_GEMM_HW_N_TILE;
    const uint32_t packets = ((m + lanes - 1) / lanes) * lanes;
    const uint32_t outputs = fused ? m / 2 : m;
    const float canary = -12345.0f;
    std::vector<float> expected(outputs + 2, canary), actual = expected;
    hls::stream<shared_output_packet> stream;
    for (uint32_t i = 0; i < packets; ++i) {
        shared_output_packet p;
        uint32_t bits = i * 0x9e3779b9u;
        std::memcpy(&p.value, &bits, sizeof(bits));
        p.index = fused ? i / 2 : i;
        p.valid = i < m && (!fused || (i & 1u));
        if (invalid == 1 && p.index % 3 == 1) p.valid = false;
        if (invalid == 2) p.valid = false;
        // Prefill is not contiguous in packet order; retain indexed stores.
        if (!decode && p.index < outputs) p.index = outputs - 1 - p.index;
        stream.write(p);
        if (p.valid) expected[p.index + 1] = p.value;
    }
    shared_output_packet marker = {};
    marker.index = 0xffffffffu;
    stream.write(marker);
    write_shared_outputs(stream, actual.data() + 1, packets, m, fused, decode);
    if (stream.read().index != marker.index ||
        std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float))) {
        std::fprintf(stderr, "writer mismatch m=%u fused=%d decode=%d invalid=%u\n",
                     m, fused, decode, invalid);
        return false;
    }
    return true;
}

int main() {
    for (uint32_t m = 1; m <= 66; ++m) {
        for (unsigned invalid = 0; invalid < 3; ++invalid) {
            for (unsigned decode = 0; decode < 2; ++decode) {
                if (!check(m, false, decode != 0, invalid)) return 1;
                if (!(m & 1u) && !check(m, true, decode != 0, invalid)) return 1;
            }
        }
    }
    std::puts("Decode writer: tails, invalid packets, guards and prefill PASS");
    return 0;
}
