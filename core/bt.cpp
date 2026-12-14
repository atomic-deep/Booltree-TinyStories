#include "bt.h"
#include <algorithm>
#include <cstring>

namespace bt {

void Rng::reset(uint32_t seed) {
    state[0] = seed;
    for (index = 1; index < 624; ++index) {
        uint32_t x = state[index - 1];
        state[index] = 1812433253u * (x ^ (x >> 30)) + index;
    }
}

uint32_t Rng::next() {
    if (index == 624) {
        for (int i = 0; i < 624; ++i) {
            uint32_t y = (state[i] & 0x80000000u) | (state[(i + 1) % 624] & 0x7fffffffu);
            state[i] = state[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0u);
        }
        index = 0;
    }
    uint32_t y = state[index++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}

double Rng::draw() {
    double lo = next();
    double u = (lo + next() * 4294967296.0) * 0x1p-64;
    return u < 1 ? u : 0x1.fffffffffffffp-1;
}

static bool permutation(const uint16_t *p) {
    uint8_t seen[V / 8] = {};
    for (unsigned i = 0; i < V; ++i) {
        uint16_t x = p[i];
        if (x >= V || (seen[x / 8] & (1 << (x % 8)))) return false;
        seen[x / 8] |= 1 << (x % 8);
    }
    return true;
}

static unsigned hash_pair(uint16_t a, uint16_t b) {
    return (((uint32_t(a) << 11) + b) * 2654435761u) >> 20;
}

struct Header {
    char magic[8];
    uint32_t variant, vocab, dim, ff, layers, depth, bytes, reserved;
    uint32_t leaves, unused, tokenizer, models, count, dictionary;
};
static_assert(sizeof(Header) == 64);

bool Engine::load(const void *data, size_t bytes) {
    if (!data || bytes < sizeof(Header) || bytes > 8 * 1024 * 1024 || (uintptr_t(data) & 15))
        return false;
    Header h;
    std::memcpy(&h, data, sizeof(h));
    constexpr unsigned pair_count = V - 257;
    constexpr unsigned tables = 256 + 2 * pair_count + V + 1;
    if (std::memcmp(h.magic, "BTESP001", 8) || h.variant != variant || h.vocab != V ||
        h.depth != Depth || h.bytes != bytes || h.reserved || h.unused ||
        h.leaves != sizeof(Header) || h.tokenizer != h.leaves + V * 2 || h.models % 16 ||
        h.models > bytes || h.models < h.tokenizer + tables * 2 || h.count != 1 ||
        h.dim != 64 || h.ff != 128 || h.layers != 5 ||
        h.dictionary >= bytes)
        return false;

    auto raw = static_cast<const uint8_t *>(data);
    size_t cursor = h.models, max_kv = 0;
    for (unsigned i = 0; i < h.count; ++i) {
        if (sizeof(Spec) > bytes - cursor) return false;
        auto &s = spec[i];
        std::memcpy(&s, raw + cursor, sizeof(s));
        cursor += sizeof(s);
        if (!s.bytes || s.bytes > bytes - cursor ||
            s.bytes != Story::weight_bytes(s.dim, s.ff, s.layers))
            return false;
        max_kv = std::max(max_kv, Story::kv_bytes(s.dim, s.layers));
        weights[i] = raw + cursor;
        cursor += s.bytes;
    }
    constexpr size_t sparse_bytes = Sparse::Rows * Sparse::RowBytes;
    if (sparse_bytes > bytes - cursor) return false;
    story.sparse_.table = raw + cursor;
    cursor += sparse_bytes;
    if (cursor != h.dictionary || spec[0].dim != h.dim || spec[0].ff != h.ff ||
        spec[0].layers != h.layers)
        return false;

    leaf = reinterpret_cast<const uint16_t *>(raw + h.leaves);
    if (!permutation(leaf)) return false;
    for (unsigned i = 0; i < V; ++i) inverse[leaf[i]] = i;

    bytes_to_ids = reinterpret_cast<const uint16_t *>(raw + h.tokenizer);
    merges = bytes_to_ids + 256;
    starts = merges + 2 * pair_count;
    constexpr size_t route_bytes = V * sizeof(uint16_t);
    if (starts[0] || h.tokenizer + tables * 2 + starts[V] + route_bytes + ContextHead::Bytes > h.models) return false;
    story.context_.load(raw + h.models - route_bytes - ContextHead::Bytes, inverse[0]);
    story.sparse_.routes = reinterpret_cast<const uint16_t *>(raw + h.models - route_bytes);
    for (unsigned i = 0; i < V; ++i) {
        const unsigned route = story.sparse_.routes[i];
        if ((route & 2047) + (route >> 11) >= V) return false;
    }
    for (unsigned i = 0; i < V; ++i)
        if (starts[i] >= starts[i + 1]) return false;
    const auto *pieces = reinterpret_cast<const uint8_t *>(starts + V + 1);
    for (unsigned i = 0; i < 256; ++i) {
        unsigned id = bytes_to_ids[i];
        if (!id || id > 256 || starts[id + 1] - starts[id] != 1 || pieces[starts[id]] != i)
            return false;
    }

    std::memset(merge_index, 0, sizeof(merge_index));
    for (unsigned i = 0; i < pair_count; ++i) {
        unsigned id = 257 + i;
        auto a = merges[2 * i], b = merges[2 * i + 1];
        if (!a || !b || a >= id || b >= id) return false;
        int left = starts[a + 1] - starts[a], right = starts[b + 1] - starts[b];
        if (left + right != starts[id + 1] - starts[id] ||
            std::memcmp(pieces + starts[id], pieces + starts[a], left) ||
            std::memcmp(pieces + starts[id] + left, pieces + starts[b], right))
            return false;
        unsigned j = hash_pair(a, b);
        while (merge_index[j]) {
            unsigned prev = merge_index[j] - 257;
            if (merges[2 * prev] == a && merges[2 * prev + 1] == b) return false;
            j = (j + 1) & 4095;
        }
        merge_index[j] = id;
    }
    if (!guard.load(raw + h.dictionary, bytes - h.dictionary, *this, leaf)) return false;
    if (!story.reserve_kv(max_kv)) return false;
    story_count = h.count;
    return select_story(0);
}

bool Engine::select_story(unsigned index) {
    if (index >= story_count) return false;
    const auto &s = spec[index];
    if (!story.load(weights[index], s.bytes, s.dim, s.ff, s.layers)) return false;
    story_index = index;
    reset(0);
    return true;
}

const char *Engine::piece(uint16_t id, int *len) const {
    if (id >= V) {
        *len = 0;
        return "";
    }
    *len = starts[id + 1] - starts[id];
    return reinterpret_cast<const char *>(starts + V + 1) + starts[id];
}

uint16_t Engine::pair_id(uint16_t a, uint16_t b) const {
    for (unsigned j = hash_pair(a, b); merge_index[j]; j = (j + 1) & 4095) {
        unsigned i = merge_index[j] - 257;
        if (merges[2 * i] == a && merges[2 * i + 1] == b) return i + 257;
    }
    return V;
}

static int category(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 1;
    if (c >= '0' && c <= '9') return 2;
    if ((c >= 9 && c <= 13) || c == 32) return 0;
    return 3;
}

static int contraction(const char *p) {
    if (*p != '\'') return 0;
    if (p[1] == 's' || p[1] == 't' || p[1] == 'm' || p[1] == 'd') return 2;
    if ((p[1] == 'r' && p[2] == 'e') || (p[1] == 'v' && p[2] == 'e') ||
        (p[1] == 'l' && p[2] == 'l'))
        return 3;
    return 0;
}

// ByteLevel regex pre-tokenization for ASCII prompts. Reject non-ASCII
// explicitly so different Unicode category boundaries cannot go unnoticed.
int Engine::encode(const char *text, uint16_t *ids, int cap) const {
    if (!text || !ids || cap < 1) return -1;
    for (auto p = text; *p; ++p)
        if (uint8_t(*p) >= 128) return -1;
    int n = 0;
    ids[n++] = 0;
    const char *p = text;
    while (*p) {
        const char *start = p;
        if (!std::strncmp(p, "<|endoftext|>", 13)) {
            if (n == cap) return -1;
            ids[n++] = 0;
            p += 13;
            continue;
        }
        int count = contraction(p);
        if (count)
            p += count;
        else {
            if (*p == ' ' && p[1] && category(p[1]) && std::strncmp(p + 1, "<|endoftext|>", 13))
                ++p;
            int kind = category(*p);
            do {
                ++p;
            } while (*p && category(*p) == kind && std::strncmp(p, "<|endoftext|>", 13));
            if (!kind && *p && p - start > 1) --p;
        }
        int first = n;
        while (start != p) {
            if (n == cap) return -1;
            ids[n++] = bytes_to_ids[uint8_t(*start++)];
        }
        while (n - first > 1) {
            unsigned best = V;
            int at = 0;
            for (int i = first; i + 1 < n; i++) {
                unsigned r = pair_id(ids[i], ids[i + 1]);
                if (r < best) {
                    best = r;
                    at = i;
                }
            }
            if (best == V) break;
            ids[at] = best;
            --n;
            std::memmove(ids + at + 1, ids + at + 2, (n - at - 1) * sizeof(*ids));
        }
    }
    return n;
}

void Engine::reset(uint32_t seed) {
    story.reset();
    rng.reset(seed);
}

void Engine::consume(uint16_t token) {
    if (token < V) story.context_.push(inverse[token]);
    story.consume(token);
}

uint16_t Engine::sample() {
    const double first = rng.draw();
    return guard.enabled ? guard.sample(story, first) : leaf[story.sample(first, rng.draw())];
}
} // namespace bt
