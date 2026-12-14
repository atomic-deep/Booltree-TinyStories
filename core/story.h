#pragma once
#include <stddef.h>
#include <atomic>
#include "sparse.h"
#include "context_head.h"
#include <stdint.h>

namespace bt {

// One sequence per Story. Keep this object in internal SRAM on the S3.
// Weights and the optional cache are borrowed. Only the KV ring is owned.
struct alignas(16) Story {
    Story() = default;
    ~Story();
    Story(const Story &) = delete;
    Story &operator=(const Story &) = delete;

    static size_t weight_bytes(unsigned dim, unsigned ff, unsigned layers);
    static size_t kv_bytes(unsigned dim, unsigned layers);
    bool load(const void *weights, size_t bytes, unsigned dim, unsigned ff, unsigned layers);
    // Stage projections, then KV heads. Call at the start of a sequence.
    static constexpr size_t block_bytes() { return Window * KvStride; }
    void cache(void *aligned_buf, size_t bytes, void *const *extra = nullptr, unsigned blocks = 0);
    unsigned dim() const { return dim_; }
    size_t kv_capacity() const { return kv_capacity_; }
    size_t projection_bytes() const { return projection_bytes_; }
    unsigned cached_heads() const { return cached_heads_; }
    void begin_parallel() { parallel_ = true; }
    void end_parallel();
    void worker();
    void reset();
    void consume(uint16_t token);
    const float *hidden() const { return hidden_; }

    // Draws are uniform in [0,1). The output and the logprob input are
    // leaf indices, whereas consume takes a vocabulary token ID.
    float temperature = 1.f, min_p = 0.f, top_p = 1.f;
    uint16_t sample(double first, double second);
    // Raw, untruncated log probability. Independent of the sampler settings.
    double logprob(uint16_t leaf, float temp = 1.f);

  private:
    friend class WordGuard;
    friend struct Engine;
    Sparse sparse_;
    ContextHead context_;
    static constexpr unsigned MaxDim = 64, MaxFF = 128, MaxLayers = 5;
    static constexpr unsigned Head = 32, Window = 256, Groups = 64, Slots = 32;
    static constexpr unsigned Vocab = Groups * Slots;
    static constexpr unsigned Windows[MaxLayers] = {64, 64, 128, 256, 256};
    static constexpr unsigned Widths[MaxLayers] = {128, 128, 128, 48, 128};
    struct Matrix {
        const int8_t *source, *data;
        unsigned rows, cols;
        size_t bytes() const { return rows * (cols + sizeof(float)); }
        const float *scales() const { return reinterpret_cast<const float *>(data + rows * cols); }
    };
    struct Layer {
        const float *norm_att, *norm_ff;
        Matrix qkv, out, up, down;
    };
    unsigned dim_ = 0, layers_ = 0;
    uint32_t pos_ = 0;
    // Per-head scale for each token. Transposed value tiles let the same
    // signed-byte dot kernel compute both attention scores and weighted sums.
    static constexpr unsigned Tile = 64;
    static constexpr size_t KvStride = 2 * (Head + sizeof(float));
    struct KvHead {
        int8_t *keys, *values;
        float *key_scale, *value_scale;
    };
    unsigned place_heads(unsigned first, int8_t *data, size_t bytes);
    bool reserve_kv(size_t bytes);
    size_t kv_capacity_ = 0;
    int8_t *kv_ = nullptr;
    KvHead ring_[MaxLayers * MaxDim / Head];
    size_t projection_bytes_ = 0;
    unsigned cached_heads_ = 0;
    static constexpr unsigned Project = MaxLayers + 1, Expert = MaxLayers + 2, Stop = MaxLayers + 3;
    struct Projection {
        const Matrix *weights;
        float *output;
        float scale;
        bool residual;
    } projection_{};
    void project_rows(const Projection &p, unsigned first, unsigned count);
    std::atomic<unsigned> job_{0};
    bool parallel_ = false;
    void head(unsigned layer, unsigned offset, float *scores, int8_t *quant, int32_t *sums);
    Matrix embed_, groups_, children_;
    Layer layer_[MaxLayers];
    const float *norm_out_;
    alignas(16) float state_[MaxDim], hidden_[MaxDim], qkv_[3 * MaxDim], act_[MaxFF];
    alignas(16) float scores_[Window], freq_[Head / 2], cos_[Head / 2], sin_[Head / 2];
    alignas(16) int8_t quant_[2 * Tile];
    alignas(16) int32_t sums_[Window];
    static_assert(Window >= 3 * MaxDim && 2 * Tile >= MaxFF);

    float quantize(const float *x, unsigned n);
    void project(const Matrix &w, const float *x, float *y, bool residual);
    void norm(const float *scale);
    unsigned expert_row_;
    float expert_scale_;
    void expert(unsigned row);
    void expert_rows(unsigned first, unsigned end);
    void attend(unsigned layer);
    void logits(const Matrix &w, unsigned start, unsigned count, float scale);
    unsigned pick(unsigned count, double draw);
};

static_assert(sizeof(Story) <= 32768, "Keep Story in internal SRAM");
} // namespace bt
