#pragma once
#include <stdint.h>
#include <cstring>

namespace bt {

struct ContextHead {
    static constexpr unsigned Bytes = 480 + 528;
    void load(const uint8_t *data, unsigned end_leaf) {
        weights = reinterpret_cast<const int8_t *>(data);
        frequency = data + 480;
        end_ = end_leaf;
    }

    void reset() {
        size = 0;
        std::memset(counts, 0, sizeof counts);
    }

    void push(uint16_t leaf) {
        if (leaf == end_) return reset();
        if (size >= 256) --counts[history[(size - 256) & 511] >> 5];
        const unsigned g = leaf >> 5;
        older[size & 255] = newest[g];
        newest[g] = uint8_t(size);
        ++counts[g];
        history[size++ & 511] = leaf;
    }

    void adjust(float *scores, unsigned start, unsigned count) const {
        if (!weights) return;
        if (count == 64) adjust_level<true>(scores, 0);
        else adjust_level<false>(scores, start);
    }

  private:
    static unsigned distance(unsigned d) {
        return d == 1 ? 1 : d < 5 ? 2 : d < 15 ? 3 : d < 40 ? 4 : d < 100 ? 5 : 6;
    }

    unsigned depth(unsigned j) const {
        unsigned k = 0;
        while (k < 4 && k < j && history[(size - 1 - k) & 511] == history[(j - 1 - k) & 511]) ++k;
        return k;
    }

    template<bool groups> void adjust_level(float *scores, unsigned start) const {
        constexpr unsigned count = groups ? 64 : 32;
        const unsigned stage = size < 3 ? 0 : size < 20 ? 1 : size < 64 ? 2 : size < 128 ? 3 :
                               size < 190 ? 4 : size < 256 ? 5 : size < 320 ? 6 : 7;
        struct Hit {
            uint8_t distance, matches, count;
        } hits[count]{};
        if constexpr (groups) {
            for (unsigned i = 0; i < count; ++i) {
                if (!counts[i]) continue;
                hits[i].count = counts[i] < 3 ? counts[i] : 3;
                hits[i].distance = distance(1 + uint8_t(size - 1 - newest[i]));
            }
            if (size > 1) {
                const unsigned recent = history[(size - 1) & 511];
                const unsigned first = size > 256 ? size - 256 : 1;
                for (unsigned j = first; j < size; ++j) {
                    if (history[(j - 1) & 511] != recent) continue;
                    auto &h = hits[history[j & 511] >> 5];
                    const unsigned k = depth(j);
                    if (k > h.matches) h.matches = k;
                }
            }
        } else {
            // Only visit past tokens belonging to this leaf group.
            const unsigned g = start >> 5;
            uint8_t slot = newest[g];
            for (unsigned n = counts[g]; n; --n, slot = older[slot]) {
                const unsigned d = 1 + uint8_t(size - 1 - slot);
                const unsigned j = size - d;
                auto &hit = hits[history[j & 511] & 31];
                if (!hit.count) hit.distance = distance(d);
                if (hit.count < 3) ++hit.count;
                const unsigned k = depth(j);
                if (k > hit.matches) hit.matches = k;
            }
        }
        const int8_t *w = weights + (groups ? 0 : 240);
        const float slope = 1.f + w[stage] * (1.f / 1024.f);
        const unsigned end = groups ? end_ >> 5 : end_ - start;
        float peak = scores[0];
        for (unsigned i = 1; i < count; ++i)
            if (scores[i] > peak) peak = scores[i];
        for (unsigned i = 0; i < count; ++i) {
            float z = scores[i] - peak;
            int shift = i == end ? w[8 + stage] : 0;
            auto hit = hits[i];
            if (hit.count) {
                const unsigned id = groups ? i : 64 + start + i;
                const unsigned f = (frequency[id / 4] >> (2 * (id & 3))) & 3;
                const unsigned d = hit.distance, k = hit.matches;
                const unsigned b = z == 0 ? 0 : z > -1 ? 1 : z > -2 ? 2 : z > -4 ? 3 : z > -7 ? 4 : 5;
                shift += w[16 + f * 8 + d] + w[48 + f * 8 + k] + w[80 + f * 4 + hit.count] +
                         w[96 + f * 8 + b] + w[128 + k * 8 + b] + w[168 + k * 8 + d] + w[208 + f * 8 + stage];
            }
            scores[i] = z * slope + float(shift) * (1.f / 64.f);
        }
    }

    unsigned end_ = 0;
    uint16_t history[512], counts[64]{};
    uint8_t older[256], newest[64]{};
    unsigned size = 0;

    const int8_t *weights = nullptr;
    const uint8_t *frequency = nullptr;
};
} // namespace bt
