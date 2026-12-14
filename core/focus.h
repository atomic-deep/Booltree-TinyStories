#pragma once
#include <stdint.h>
#include <stddef.h>

namespace bt {
struct Engine;
struct Story;

// Optional on-device sampler. The model still predicts both levels of
// its tree. This state limits legal spellings and tracks prompt words.
class WordGuard {
    struct Node {
        uint32_t first;
        uint16_t token, flags;
        unsigned count() const { return flags & 0x7ff; }
        int tail() const { return (flags >> 11) & 7; }
        bool terminal() const { return flags & 0x8000; }
    };
    static_assert(sizeof(Node) == 8);
    enum Kind : uint8_t {
        Other,
        End,
        Plain,
        Spaced,
        Space,
        Line,
        Mark,
        Stop,
        Open,
        Quote,
        Close,
        Suffix
    };
    struct Mask {
        uint32_t lane[64];
        void add(unsigned leaf) { lane[leaf >> 5] |= 1u << (leaf & 31); }
        void remove(unsigned leaf) { lane[leaf >> 5] &= ~(1u << (leaf & 31)); }
        bool has(unsigned leaf) const { return lane[leaf >> 5] & (1u << (leaf & 31)); }
        void merge(const Mask &more) {
            for (int i = 0; i < 64; ++i) lane[i] |= more.lane[i];
        }
    };
    const Node *nodes = nullptr;
    const uint16_t *inverse = nullptr, *tokens = nullptr;
    Kind kind[2048];
    Mask start[8]{}, spaced[8]{}, marks{}, contractions{}, legal{}, unmentioned{};
    static constexpr int MaxWords = 12, MaxParts = 20, Recent = 72;
    struct Word {
        uint16_t ids[MaxParts];
        int n, hits, last;
    };
    Word subject[MaxWords];
    int words = 0, length = 0, steps = 0;
    unsigned at = 0;
    uint16_t prefix[MaxParts], history[256];
    Kind last = End;
    bool quoted = false;
    int available = 256;
    unsigned edge(unsigned index, uint16_t id) const;
    void take(uint16_t id);
    void choices();
    // Two subject passes and one repetition pass bound the writes per token.
    uint16_t touched[2 * MaxWords + Recent];
    unsigned touched_count = 0;
    float bias[2048]{};
    float group_bias[64];
    void boost(uint16_t id, float value);

  public:
    bool enabled = false;
    bool ready() const { return nodes != nullptr; }
    bool load(const void *data, size_t bytes, Engine &eng, const uint16_t *order);
    void begin(Engine &eng, const char *opening, int budget);
    uint16_t sample(Story &net, double draw);
};
} // namespace bt
