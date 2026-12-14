#include "story.h"
#include "story_dot.h"
#include "story_math.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif

namespace bt {
namespace {
void release_kv(void *p) {
#ifdef ESP_PLATFORM
    heap_caps_free(p);
#else
    std::free(p);
#endif
}

double log_softmax(const float *v, unsigned n, unsigned target, float temp) {
    float peak = v[0];
    for (unsigned i = 1; i < n; ++i)
        if (v[i] > peak) peak = v[i];
    double sum = 0;
    const double inv = 1.0 / temp;
    for (unsigned i = 0; i < n; ++i) sum += std::exp((double(v[i]) - peak) * inv);
    return (double(v[target]) - peak) * inv - std::log(sum);
}
} // namespace

Story::~Story() { release_kv(kv_); }

size_t Story::kv_bytes(unsigned dim, unsigned layers) {
    if (dim != MaxDim || layers != MaxLayers) return 0;
    size_t positions = 0;
    for (auto window : Windows) positions += window;
    return positions * (dim / Head) * KvStride;
}

size_t Story::weight_bytes(unsigned dim, unsigned ff, unsigned layers) {
    if (!kv_bytes(dim, layers) || ff != MaxFF) return 0;
    const size_t row = dim + sizeof(float);
    const size_t norm = dim * sizeof(float);
    size_t bytes = (2 * Vocab + Groups) * row + norm;
    for (auto width : Widths)
        bytes += 2 * norm + (4 * dim + width) * row + dim * (width + sizeof(float));
    return bytes;
}

bool Story::reserve_kv(size_t bytes) {
    if (bytes <= kv_capacity_) return true;
#ifdef ESP_PLATFORM
    void *ring = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
#else
    void *ring = std::malloc(bytes);
#endif
    if (!ring) return false;
    // Zero-weight padding in partial tiles still reads the unused lanes.
    std::memset(ring, 0, bytes);
    release_kv(kv_);
    kv_ = static_cast<int8_t *>(ring);
    kv_capacity_ = bytes;
    return true;
}

// Four 64-position heads fit the first block, two 128-position heads the
// second, and each 256-position head occupies a whole block.
unsigned Story::place_heads(unsigned first, int8_t *data, size_t bytes) {
    while (first < layers_ * dim_ / Head) {
        const unsigned n = Windows[first / (dim_ / Head)];
        const size_t size = n * KvStride;
        if (bytes < size) break;
        auto *scales = reinterpret_cast<float *>(data + 2 * n * Head);
        ring_[first++] = {data, data + n * Head, scales, scales + n};
        data += size;
        bytes -= size;
    }
    return first;
}

bool Story::load(const void *weights, size_t bytes, unsigned dim, unsigned ff, unsigned layers) {
    if (!weights || (uintptr_t(weights) & 15) || !bytes || bytes != weight_bytes(dim, ff, layers))
        return false;
    if (!reserve_kv(kv_bytes(dim, layers))) return false;
    dim_ = dim;
    layers_ = layers;
    projection_bytes_ = cached_heads_ = 0;
    place_heads(0, kv_, kv_capacity_);
    auto *cursor = static_cast<const int8_t *>(weights);
    auto matrix = [&](unsigned rows, unsigned cols) {
        Matrix m{cursor, cursor, rows, cols};
        cursor += m.bytes();
        return m;
    };
    auto weights_norm = [&]() {
        auto *p = reinterpret_cast<const float *>(cursor);
        cursor += dim * sizeof(float);
        return p;
    };
    embed_ = matrix(Vocab, dim);
    for (unsigned i = 0; i < layers; ++i) {
        Layer &l = layer_[i];
        l.norm_att = weights_norm();
        l.qkv = matrix(3 * dim, dim);
        l.out = matrix(dim, dim);
        l.norm_ff = weights_norm();
        l.up = matrix(Widths[i], dim);
        l.down = matrix(dim, Widths[i]);
    }
    norm_out_ = weights_norm();
    groups_ = matrix(Groups, dim);
    children_ = matrix(Vocab, dim);
    for (unsigned i = 0; i < Head / 2; ++i)
        freq_[i] = float(std::pow(10000., -double(i) / (Head / 2)));
    reset();
    return true;
}

void Story::cache(void *aligned_buf, size_t bytes, void *const *extra, unsigned blocks) {
    if (!kv_ || pos_) return;
    const unsigned heads = layers_ * dim_ / Head;
    projection_bytes_ = cached_heads_ = 0;
    place_heads(0, kv_, kv_capacity_);

    // Keep frequently read projections ahead of KV heads. Sparse reads
    // from embeddings and the leaves stay in the model image.
    auto stage = [&](void *buf, size_t remaining, bool primary) {
        auto *dst = static_cast<int8_t *>(buf);
        if (!dst || (uintptr_t(dst) & 15)) remaining = 0;
        auto copy = [&](Matrix &w) {
            if (primary) w.data = w.source;
            if (w.data != w.source || w.bytes() > remaining) return;
            std::memcpy(dst, w.source, w.bytes());
            w.data = dst;
            dst += w.bytes();
            remaining -= w.bytes();
            projection_bytes_ += w.bytes();
        };
        for (unsigned i = 0; i < layers_; ++i) {
            Layer &l = layer_[i];
            copy(l.qkv);
            copy(l.out);
            copy(l.up);
            copy(l.down);
        }
        copy(groups_);
        if (!primary && cached_heads_ < heads && remaining) {
            std::memset(dst, 0, remaining);
            cached_heads_ = place_heads(cached_heads_, dst, remaining);
        }
    };
    stage(aligned_buf, bytes, true);
    for (unsigned i = 0; extra && i < blocks; ++i) stage(extra[i], block_bytes(), false);
}

void Story::reset() {
    // Attention only reads keys and values written since this reset.
    pos_ = 0;
    sparse_.reset();
    context_.reset();
    std::memset(hidden_, 0, sizeof(hidden_));
}

static inline float quantize_into(const float *x, unsigned n, int8_t *dst) {
    float peak = 0;
    for (unsigned i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > peak) peak = a;
    }
    const float inv = peak > 0 ? 127.f / peak : 0.f;
    for (unsigned i = 0; i < n; ++i) dst[i] = int8_t(int(x[i] * inv + (x[i] < 0 ? -.5f : .5f)));
    return peak / 127.f;
}

float Story::quantize(const float *x, unsigned n) { return quantize_into(x, n, quant_); }

void Story::project_rows(const Projection &p, unsigned first, unsigned count) {
    const Matrix &w = *p.weights;
    story_dot(w.data + first * w.cols, quant_, sums_ + first, count, w.cols);
    const auto *sw = w.scales();
    const float sx = p.scale;
    for (unsigned i = first; i < first + count; ++i) {
        const float v = float(sums_[i]) * (sw[i] * sx);
        p.output[i] = p.residual ? p.output[i] + v : v;
    }
}

void Story::project(const Matrix &w, const float *x, float *y, bool residual) {
    projection_ = {&w, y, quantize(x, w.cols), residual};
    if (!parallel_) {
        project_rows(projection_, 0, w.rows);
        return;
    }
    // Both cores read the same quantized vector and write disjoint rows.
    job_.store(Project, std::memory_order_release);
    project_rows(projection_, 0, w.rows / 2);
    while (job_.load(std::memory_order_acquire)) {
    }
}

void Story::norm(const float *scale) {
    float sum = 0;
    for (unsigned i = 0; i < dim_; ++i) sum += state_[i] * state_[i];
    const float inv = 1.f / std::sqrt(sum / float(dim_) + 1e-5f);
    for (unsigned i = 0; i < dim_; ++i) hidden_[i] = (state_[i] * inv) * scale[i];
}

void Story::head(unsigned layer, unsigned h, float *scores, int8_t *quant, int32_t *sums) {
    const unsigned window = Windows[layer];
    const unsigned slot = pos_ & (window - 1);
    const unsigned count = pos_ < window ? pos_ + 1 : window;
    auto &ring = ring_[(layer * dim_ + h) / Head];
    float *out = act_ + h;
    float *q = qkv_ + h;
    float *k = q + dim_;
    float *v = k + dim_;
    for (unsigned i = 0; i < Head / 2; ++i) {
        const float c = cos_[i], s = sin_[i];
        const unsigned j = 2 * i;
        const float qe = q[j], ke = k[j];
        q[j] = qe * c - q[j + 1] * s;
        q[j + 1] = q[j + 1] * c + qe * s;
        k[j] = ke * c - k[j + 1] * s;
        k[j + 1] = k[j + 1] * c + ke * s;
    }
    ring.key_scale[slot] = quantize_into(k, Head, quant);
    std::memcpy(ring.keys + slot * Head, quant, Head);
    ring.value_scale[slot] = quantize_into(v, Head, quant);
    int8_t *column = ring.values + (slot / Tile) * Head * Tile + slot % Tile;
    for (unsigned j = 0; j < Head; ++j) column[j * Tile] = quant[j];

    // K, V and their scores all use the same physical ring order. No need
    // to shuffle them back into chronological order when the ring wraps.
    const float scale = quantize_into(q, Head, quant) * 0.1767766952966369f;
    story_dot(ring.keys, quant, sums, count, Head);
    float peak = -INFINITY;
    for (unsigned i = 0; i < count; ++i) {
        const float s = float(sums[i]) * (scale * ring.key_scale[i]);
        scores[i] = s;
        if (s > peak) peak = s;
    }
    float sum = 0, max_weight = 0;
    for (unsigned i = 0; i < count; ++i) {
        const float p = story_exp(scores[i] - peak);
        sum += p;
        scores[i] = p * ring.value_scale[i];
        if (scores[i] > max_weight) max_weight = scores[i];
    }
    if (max_weight == 0) {
        std::memset(out, 0, Head * sizeof(float));
        return;
    }

    // Represent the nonnegative attention weights with two base-128
    // digits. A single Q8 digit would discard many low-mass tokens.
    // The maximum accumulated magnitude, 256*127*16383, fits int32.
    const float inv = 16383.f / max_weight;
    int32_t *acc = sums + 2 * Head;
    std::memset(acc, 0, Head * sizeof(int32_t));
    for (unsigned t = 0; t < count; t += Tile) {
        const unsigned n = count - t < Tile ? count - t : Tile;
        if (n < Tile) std::memset(quant, 0, 2 * Tile);
        for (unsigned i = 0; i < n; ++i) {
            const int weight = int(scores[t + i] * inv + .5f);
            quant[i] = int8_t(weight >> 7);
            quant[Tile + i] = int8_t(weight & 127);
        }
        const auto *values = ring.values + t * Head;
        story_dot(values, quant, sums, Head, Tile);
        story_dot(values, quant + Tile, sums + Head, Head, Tile);
        for (unsigned j = 0; j < Head; ++j) acc[j] += sums[j] * 128 + sums[Head + j];
    }
    const float coeff = max_weight / (16383.f * sum);
    for (unsigned j = 0; j < Head; ++j) out[j] = float(acc[j]) * coeff;
}

// The worker owns the second head, its scratch arrays and its KV ring.
void Story::worker() {
    alignas(16) float scores[Window];
    alignas(16) int8_t quant[2 * Tile];
    alignas(16) int32_t sums[Window];
    for (;;) {
        const unsigned job = job_.load(std::memory_order_acquire);
        if (!job) continue;
        if (job <= MaxLayers) head(job - 1, Head, scores, quant, sums);
        if (job == Expert) expert_rows(32, 64);
        if (job == Project) {
            const unsigned half = projection_.weights->rows / 2;
            project_rows(projection_, half, half);
        }
        job_.store(0, std::memory_order_release);
        if (job == Stop) return;
    }
}

void Story::end_parallel() {
    if (!parallel_) return;
    job_.store(Stop, std::memory_order_release);
    while (job_.load(std::memory_order_acquire)) {
    }
    parallel_ = false;
}

void Story::attend(unsigned layer) {
    if (parallel_ && dim_ == 2 * Head) {
        job_.store(layer + 1, std::memory_order_release);
        head(layer, 0, scores_, quant_, sums_);
        while (job_.load(std::memory_order_acquire)) {
        }
    } else {
        for (unsigned h = 0; h < dim_; h += Head) head(layer, h, scores_, quant_, sums_);
    }
}

void Story::expert(unsigned start) {
    if (!sparse_.table) return;
    expert_row_ = start;
    float norm2 = 0;
    for (unsigned i = 0; i < 64; ++i) norm2 += state_[i] * state_[i];
    expert_scale_ = quantize(state_, 64) / (4096.f * std::sqrt(norm2 / 64.f + 1e-5f));
    if (!parallel_) {
        expert_rows(0, 64);
        return;
    }
    job_.store(Expert, std::memory_order_release);
    expert_rows(0, 32);
    while (job_.load(std::memory_order_acquire)) {
    }
}

void Story::expert_rows(unsigned first, unsigned end) {
    sparse_.project(expert_row_ + first, end - first, quant_, state_ + first, expert_scale_);
}

void Story::consume(uint16_t token) {
    if (!kv_ || token >= Vocab) return;
    const auto *row = embed_.data + token * dim_;
    const float scale = embed_.scales()[token];
    for (unsigned i = 0; i < dim_; ++i) state_[i] = float(row[i]) * scale;
    const unsigned prev = token ? sparse_.previous() : 0;
    sparse_.apply(token, state_);
    for (unsigned i = 0; i < Head / 2; ++i) {
        const float angle = float(pos_) * freq_[i];
        story_angle(angle, cos_[i], sin_[i]);
    }
    for (unsigned i = 0; i < layers_; ++i) {
        const Layer &l = layer_[i];
        norm(l.norm_att);
        project(l.qkv, hidden_, qkv_, false);
        attend(i);
        project(l.out, act_, state_, true);
        norm(l.norm_ff);
        project(l.up, hidden_, act_, false);
        for (unsigned j = 0; j < l.up.rows; ++j)
            if (act_[j] < 0) act_[j] = 0;
        project(l.down, act_, state_, true);
        if (sparse_.routes && i == 0) expert(204800 + sparse_.route(prev, token) * 64);
        if (sparse_.routes && i == 1) expert(335872 + sparse_.route(token, prev) * 64);
    }
    norm(norm_out_);
    ++pos_;
}

void Story::logits(const Matrix &w, unsigned start, unsigned count, float scale) {
    story_dot(w.data + start * dim_, quant_, sums_, count, dim_);
    const float *sw = w.scales() + start;
    for (unsigned i = 0; i < count; ++i) scores_[i] = float(sums_[i]) * (sw[i] * scale);
    context_.adjust(scores_, start, count);
}

unsigned Story::pick(unsigned count, double draw) {
    unsigned best = 0;
    for (unsigned i = 1; i < count; ++i)
        if (scores_[i] > scores_[best]) best = i;
    if (temperature <= 0 || top_p <= 0 || min_p > 1) return best;
    const float peak = scores_[best];
    const float inv = 1.f / temperature;
    double total = 0;
    for (unsigned i = 0; i < count; ++i) {
        const float p = story_exp((scores_[i] - peak) * inv);
        scores_[i] = p < min_p ? 0.f : p;
        total += scores_[i];
    }
    if (top_p < 1.f) {
        // Stable sort by mass, then drop the tail without changing draw order.
        uint8_t order[128];
        for (unsigned i = 0; i < count; ++i) {
            unsigned j = i;
            while (j && scores_[order[j - 1]] < scores_[i]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = uint8_t(i);
        }
        const double cutoff = top_p * total;
        total = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (total < cutoff)
                total += scores_[order[i]];
            else
                scores_[order[i]] = 0;
        }
    }
    const double target = draw * total;
    double cdf = 0;
    unsigned last = best;
    for (unsigned i = 0; i < count; ++i) {
        if (scores_[i] <= 0) continue;
        last = i;
        cdf += scores_[i];
        if (target < cdf) return i;
    }
    return last;
}

uint16_t Story::sample(double first, double second) {
    if (!kv_) return 0;
    const float scale = quantize(hidden_, dim_);
    logits(groups_, 0, Groups, scale);
    const unsigned start = pick(Groups, first) * Slots;
    logits(children_, start, Slots, scale);
    return uint16_t(start + pick(Slots, second));
}

double Story::logprob(uint16_t leaf, float temp) {
    if (!kv_ || leaf >= Vocab || !(temp > 0)) return -INFINITY;
    const unsigned group = leaf / Slots;
    const float scale = quantize(hidden_, dim_);
    logits(groups_, 0, Groups, scale);
    const double a = log_softmax(scores_, Groups, group, temp);
    logits(children_, group * Slots, Slots, scale);
    return a + log_softmax(scores_, Slots, leaf % Slots, temp);
}
} // namespace bt
