#include "bt.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <thread>

namespace {
alignas(64) uint8_t image[8 << 20], primary[166592], extra[6][bt::Story::block_bytes()];

void check(bool ok, const char *reason) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", reason);
    std::exit(1);
}

uint32_t field(size_t offset) {
    uint32_t value;
    std::memcpy(&value, image + offset, sizeof(value));
    return value;
}

int trit(const uint8_t *row, int c) {
    constexpr int divisors[] = {1, 3, 9, 27, 81};
    return row[c / 5] / divisors[c % 5] % 3 - 1;
}

void test_sparse(const uint8_t *table) {
    bt::Sparse sparse;
    sparse.table = table;
    std::mt19937 rng(74);
    uint16_t history[128];
    int size = 0;
    for (int i = 0; i < 4096; ++i) {
        if (i % 128 == 0) {
            sparse.reset();
            size = 0;
        }
        uint16_t id = i % 47 < 2 ? 0 : rng() % 2048;
        check(sparse.previous() == (size ? history[size - 1] : 0), "Wrong previous token");
        if (!id) size = 0;
        history[size++] = id;
        float state[64], sum[64]{};
        for (int c = 0; c < 64; ++c) state[c] = (c - 32) / 977.f;
        sparse.apply(id, state);

        // Recompute each key from scratch and unpack each digit without the LUT.
        for (int bank = 0; bank < 2; ++bank) {
            uint32_t h = 0;
            for (int k = 0; k < 2 + bank; ++k)
                h = (h ^ (k < size ? history[size - 1 - k] : 2048)) * 2654435761u;
            unsigned z = h / 32768;
            const auto *row = table + 14 * (bank ? 73728 + z : z * 9 / 16);
            for (int c = 0; c < 64; ++c) sum[c] += trit(row, c) * row[13] / 4096.f;
        }
        for (int c = 0; c < 64; ++c)
            check(state[c] == (c - 32) / 977.f + sum[c], "Sparse lookup mismatch");
    }
}

void test_experts(const uint8_t *table) {
    bt::Sparse sparse;
    sparse.table = table;
    std::mt19937 rng(73);
    for (unsigned expert = 0; expert < 4096; ++expert) {
        const unsigned start = 204800 + expert * 64;
        const float factor = (1 + expert % 29) / 1500001.f;
        int8_t input[64];
        float output[64], split[64];
        for (int c = 0; c < 64; ++c) {
            input[c] = int8_t(int(rng() % 255) - 127);
            output[c] = split[c] = (c - 32) / 977.f;
        }
        sparse.project(start, 64, input, output, factor);
        sparse.project(start, 32, input, split, factor);
        sparse.project(start + 32, 32, input, split + 32, factor);
        for (int r = 0; r < 64; ++r) {
            const auto *row = table + 14 * (start + r);
            int sum = 0;
            for (int c = 0; c < 64; ++c) sum += trit(row, c) * input[c];
            float expected = (r - 32) / 977.f + float(sum * row[13]) * factor;
            check(output[r] == expected && split[r] == expected, "Expert projection mismatch");
        }
    }
}

void test_history(const uint8_t *calibration) {
    bt::ContextHead head;
    head.load(calibration, 1264);
    head.reset();
    for (unsigned i = 0; i < 1024; ++i) head.push(i % 32);
    float wrapped[32]{}, fresh[32]{};
    head.adjust(wrapped, 0, 32);
    head.push(1264);
    for (unsigned i = 0; i < 512; ++i) head.push(i % 32);
    head.adjust(fresh, 0, 32);
    check(!std::memcmp(wrapped, fresh, sizeof(fresh)), "History wrap changed scores");
    head.push(1264);
    float empty[32]{};
    head.adjust(empty, 0, 32);
    check(std::memcmp(empty, fresh, sizeof(fresh)), "End token did not clear history");
}

void start(bt::Engine &engine, bool guard) {
    constexpr char prompt[] = "Izzy the pink octopus didn't like to swim.";
    uint16_t ids[128];
    int n = engine.encode(prompt, ids, 128);
    check(n > 1, "Tokenizer failed");
    engine.reset(417);
    engine.guard.enabled = guard;
    if (guard) engine.guard.begin(engine, prompt, 256);
    for (int i = 0; i < n; ++i) engine.consume(ids[i]);
}
} // namespace

int main() {
    std::ifstream file("models/booltree30.q8", std::ios::binary);
    file.read(reinterpret_cast<char *>(image), sizeof(image));
    size_t bytes = file.gcount();
    check(file.eof() && bytes > 64, "Run from the repository root with the model installed");
    bt::Engine reference, staged;
    check(!reference.load(image, bytes - 1), "Accepted a truncated image");
    for (size_t offset = 0; offset < 64; offset += 4) {
        auto saved = field(offset);
        std::memset(image + offset, 0xff, 4);
        check(!reference.load(image, bytes), "Accepted a corrupt header");
        std::memcpy(image + offset, &saved, 4);
    }
    const size_t spec = field(52), dictionary = field(60);
    const size_t routes = spec - 2048 * sizeof(uint16_t);
    const auto saved = field(routes);
    std::memset(image + routes, 0xff, 2);
    check(!reference.load(image, bytes), "Accepted an out-of-range expert");
    std::memcpy(image + routes, &saved, sizeof(saved));
    check(reference.load(image, bytes) && staged.load(image, bytes), "Invalid image");
    test_history(image + routes - bt::ContextHead::Bytes);
    check(field(spec + 12) == 447936 && spec + 16 + 447936 + 466944 * 14 == dictionary,
          "Invalid table layout");
    test_sparse(image + spec + 16 + 447936);
    test_experts(image + spec + 16 + 447936);

    void *blocks[6];
    for (int i = 0; i < 6; ++i) blocks[i] = extra[i];
    constexpr unsigned heads[] = {0, 4, 6, 7, 8, 9, 10};
    for (int n = 6; n >= -2; --n) {
        staged.reset(0);
        const size_t bytes = n >= 0 ? sizeof(primary) : n == -1 ? 13056 : 0;
        staged.story.cache(bytes ? primary : nullptr, bytes, blocks, n > 0 ? n : 0);
        check(staged.story.projection_bytes() == bytes && staged.story.kv_capacity() == 110592 &&
                  staged.story.cached_heads() == (n > 0 ? heads[n] : 0),
              "Unexpected cache placement");
        for (int guard = 0; guard <= 1; ++guard) {
            start(reference, guard);
            staged.story.begin_parallel();
            std::thread worker([&] { staged.story.worker(); });
            start(staged, guard);
            for (int i = 0; i < 256; ++i) {
                auto id = reference.sample();
                check(id == staged.sample(), "Cache changed a sample");
                reference.consume(id);
                staged.consume(id);
                check(!std::memcmp(reference.story.hidden(), staged.story.hidden(),
                                   64 * sizeof(float)),
                      "Cache changed a hidden state");
            }
            staged.story.end_parallel();
            worker.join();
        }
    }
    std::puts("Passed 4,096 sparse lookups, 4,096 experts and 4,608 decode steps across nine cache layouts.");
}
