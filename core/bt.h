#pragma once
#include <stdint.h>
#include <stddef.h>
#include "story.h"
#include "focus.h"

namespace bt {
constexpr uint32_t V = 2048, Depth = 11;

// Equivalent to std::mt19937 and generate_canonical<double,53>.
struct Rng {
    uint32_t state[624], index;
    void reset(uint32_t seed);
    uint32_t next();
    double draw();
};

// One instance per sequence, no allocation on the hot path. Keep both this
// object and the optional cache in internal SRAM on the S3.
struct alignas(16) Engine {
    static constexpr unsigned variant = 8;
    bool load(const void *data, size_t bytes);
    int encode(const char *text, uint16_t *ids, int cap) const;
    const char *piece(uint16_t id, int *len) const;
    void reset(uint32_t seed);
    void consume(uint16_t token);
    uint16_t sample();
    void cache(void *buf, size_t bytes) { story.cache(buf, bytes); }

    Story story;
    WordGuard guard;
    unsigned story_count = 0, story_index = 0;
    bool select_story(unsigned index);
    double story_logprob(uint16_t target) {
        return story.logprob(target < V ? inverse[target] : V);
    }
    uint16_t inverse[V];

  private:
    const uint8_t *weights[1] = {};
    struct Spec {
        uint32_t dim, ff, layers, bytes;
    };
    static_assert(sizeof(Spec) == 16);
    Spec spec[1] = {};
    const uint16_t *leaf = nullptr, *bytes_to_ids = nullptr;
    const uint16_t *merges = nullptr, *starts = nullptr;
    uint16_t merge_index[4096];
    Rng rng;
    uint16_t pair_id(uint16_t a, uint16_t b) const;
};
} // namespace bt
