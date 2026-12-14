#include "bt.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Tokens = std::vector<uint16_t>;

void check(bool valid, const char *reason) {
    if (!valid) throw std::runtime_error(reason);
}

struct Model {
    std::vector<uint8_t> bytes;
    unsigned index;

    Model(const char *path, unsigned member) : index(member) {
        std::ifstream file(path, std::ios::ate | std::ios::binary);
        const auto size = file.tellg();
        check(size > 64 && size <= 8 * 1024 * 1024, "bad model path or size");
        bytes.resize(size_t(size));
        file.seekg(0);
        check(bool(file.read(reinterpret_cast<char *>(bytes.data()), size)), "short model read");
    }

    std::unique_ptr<bt::Engine> open() const {
        auto e = std::make_unique<bt::Engine>();
        check(e->load(bytes.data(), bytes.size()) && index < e->story_count &&
              (!index || e->select_story(index)), "invalid model or index");
        return e;
    }
};

void sample(const Model &model) {
    auto e = model.open();
    uint32_t seed;
    unsigned count, temp, guard;
    std::string prompt;
    while (std::cin >> seed >> count >> temp >> guard) {
        check(count && count <= 256 && temp >= 20 && temp <= 150 && guard <= 1 &&
              std::cin.get() == ' ' && bool(std::getline(std::cin, prompt)), "bad request");
        if (!prompt.empty() && prompt.back() == '\r') prompt.pop_back();
        Tokens input(1024);
        int n = e->encode(prompt.c_str(), input.data(), int(input.size()));
        check(n > 0, "cannot encode prompt");
        e->guard.enabled = guard;
        e->reset(seed);
        if (guard) e->guard.begin(*e, prompt.c_str(), count);
        e->story.temperature = temp * .01f;
        for (int i = 0; i < n; ++i) e->consume(input[i]);
        for (unsigned i = 0; i < count; ++i) {
            const auto id = e->sample();
            check(id < bt::V, "invalid sample");
            e->consume(id);
            std::cout << id << (i + 1 == count ? '\n' : ' ');
        }
    }
    check(std::cin.eof(), "bad input");
}

void score(const Model &model) {
    unsigned n = 0;
    check((std::cin >> n) && n && n <= 1000, "bad story count");
    std::vector<Tokens> stories(n);
    for (auto &s : stories) {
        unsigned length;
        check((std::cin >> length) && length >= 3 && length <= 4096, "bad story length");
        s.resize(length);
        for (auto &id : s) check((std::cin >> id) && id < bt::V, "bad token");
        check(s.front() == 0 && s.back() == 0, "missing story boundary");
    }
    std::vector<double> losses(n);
    std::atomic<unsigned> next{0};
    std::vector<std::thread> workers;
    const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1u, std::min(n, 12u));
    std::vector<std::unique_ptr<bt::Engine>> engines;
    for (unsigned t = 0; t < threads; ++t) engines.emplace_back(model.open());
    for (auto &engine : engines) {
        workers.emplace_back([&, e = engine.get()] {
            for (;;) {
                const unsigned i = next.fetch_add(1);
                if (i >= n) return;
                e->reset(0);
                const auto &s = stories[i];
                for (size_t j = 1; j < s.size(); ++j) {
                    e->consume(s[j - 1]);
                    losses[i] -= e->story_logprob(s[j]);
                }
            }
        });
    }
    for (auto &w : workers) w.join();
    std::cout.precision(15);
    for (double loss : losses) {
        check(std::isfinite(loss) && loss >= 0, "invalid loss");
        std::cout << loss << '\n';
    }
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 4 && std::string(argv[2]).size() == 1, "usage: reference MODEL INDEX sample|score");
    Model model(argv[1], unsigned(argv[2][0] - '0'));
    const std::string mode = argv[3];
    if (mode == "sample") sample(model);
    else if (mode == "score") score(model);
    else check(false, "expected sample or score");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
