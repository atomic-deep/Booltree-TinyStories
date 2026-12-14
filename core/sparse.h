#pragma once
#include "story_dot.h"
#include <cstring>
#include <stdint.h>

namespace bt {
namespace sparse_detail {
struct TritTable {
    alignas(4) int8_t values[256][8]{};
    constexpr TritTable() {
        for (int i = 0; i < 256; ++i) {
            int x = i;
            for (int j = 0; j < 5; ++j) {
                values[i][j] = int8_t(x % 3 - 1);
                x /= 3;
            }
        }
    }
};
inline constexpr TritTable trits{};
} // namespace sparse_detail

struct Sparse {
    static constexpr unsigned Rows = 466944, RowBytes = 14;
    const uint8_t *table = nullptr;

    const uint16_t *routes = nullptr;
    unsigned route(unsigned primary, unsigned neighbor) const {
        const unsigned r = routes[primary];
        return (r & 2047) + ((r >> 11) & (mix(0, neighbor) >> 29));
    }

    void reset() {
        for (auto &id : prev) id = 2048;
    }

    uint16_t previous() const { return prev[0] < 2048 ? prev[0] : 0; }

    void apply(uint16_t id, float *state) {
        if (!table) return;
        if (!id) reset();
        uint32_t h = mix(0, id);
        h = mix(h, prev[0]);
        const unsigned a = ((h >> 15) * 9) >> 4;
        h = mix(h, prev[1]);
        const unsigned b = 73728 + (h >> 15);
        prev[1] = prev[0];
        prev[0] = id;
        const uint8_t *pa = table + a * RowBytes, *pb = table + b * RowBytes;
        const int sa = pa[13], sb = pb[13];
        for (int i = 0; i < 13; ++i) {
            const int8_t *va = sparse_detail::trits.values[pa[i]];
            const int8_t *vb = sparse_detail::trits.values[pb[i]];
            const int width = i == 12 ? 4 : 5;
            for (int j = 0; j < width; ++j) {
                const int sum = va[j] * sa + vb[j] * sb;
                state[5 * i + j] += sum * (1.f / 4096);
            }
        }
    }

    // Process whole eight-row tiles. Pack four trits per aligned word and
    // collect the fifth trits at the end, permuting the input the same way.
    void project(unsigned start, unsigned count, const int8_t *input, float *output,
                 float factor) const {
        alignas(16) int8_t x[64], tile[8 * 64];
        alignas(16) int32_t sums[8];
        for (unsigned j = 0; j < 13; ++j) {
            for (unsigned k = 0; k < 4; ++k) x[j * 4 + k] = input[5 * j + k];
            if (j < 12) x[52 + j] = input[5 * j + 4];
        }
        const auto *row = table + start * RowBytes;
        for (unsigned i = 0; i < count; i += 8, row += 8 * RowBytes) {
            for (unsigned r = 0; r < 8; ++r) {
                auto *dest = tile + 64 * r;
                const auto *src = row + r * RowBytes;
#ifdef ESP_PLATFORM
#pragma GCC unroll 13
#endif
                for (unsigned j = 0; j < 13; ++j) {
                    const auto *a = sparse_detail::trits.values[src[j]];
#ifdef ESP_PLATFORM
                    __builtin_memcpy(dest + 4 * j, a, 4);
#else
                    std::memcpy(dest + 4 * j, a, 4);
#endif
                    if (j < 12) dest[52 + j] = a[4];
                }
            }
            story_dot(tile, x, sums, 8, 64);
            for (unsigned r = 0; r < 8; ++r)
                output[i + r] += float(sums[r] * row[r * RowBytes + 13]) * factor;
        }
    }

  private:
    uint16_t prev[2] = {2048, 2048};

    static uint32_t mix(uint32_t hash, uint16_t id) {
        return (hash ^ id) * 0x9e3779b1u;
    }
};
} // namespace bt
